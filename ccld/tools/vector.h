/* Fast paths are private to a Runtime instance. Its Python adapter still
 * handles group registration, overlapping Works, deferred calls and timeouts. */
static PyObject *active_name, *dictionary_name;
static uint64_t serial_submissions, compact_waits, generic_submissions;
static uint64_t native_group_inserts;

/* Called only on a weak-reference sweep. Recheck the exact mapping under the
 * GIL, because Python can release it between inspecting a ref and deletion. */
static PyObject *forget_expired(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    (void)self;
    if (nargs != 3 || !PyDict_CheckExact(args[0]) || !PyLong_CheckExact(args[1])) {
        PyErr_SetString(PyExc_TypeError, "expected an identity table, id and entry");
        return NULL;
    }
    PyObject *entry = PyDict_GetItemWithError(args[0], args[1]);
    if (!entry && PyErr_Occurred()) return NULL;
    if (entry == args[2] && PyDict_DelItem(args[0], args[1]) < 0) return NULL;
    Py_RETURN_NONE;
}

static PyObject *forward(PyObject *fn, PyObject *const *args, Py_ssize_t nargs, PyObject *names) {
    return PyObject_Vectorcall(fn, args, (size_t)nargs, names);
}

static PyObject *vector_wait(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *names) {
    (void)self;
    if (nargs < 4) {
        PyErr_SetString(PyExc_TypeError, "missing wait context");
        return NULL;
    }
    if (nargs != 5 || (names && PyTuple_GET_SIZE(names))) {
        return forward(args[0], args+4, nargs-4, names);
    }
    ++compact_waits;
    return wait_default(NULL, args+1, 4);
}

static PyObject *as_method(PyObject *self, PyObject *callable) {
    (void)self;
    return PyInstanceMethod_New(callable);
}

static int pending_or_unknown(PyObject *prior, PyObject *works) {
    if (prior == Py_None) return 0;
    if (!PyTuple_CheckExact(prior) || PyTuple_GET_SIZE(prior)!=2) return 1;
    PyObject *entry = PyTuple_GET_ITEM(prior,1);
    if (!Py_IS_TYPE(entry,&record_type)) return 1;
    WorkRecord *record = (WorkRecord *)entry;
    if (record->waited || PyWeakref_GetObject(record->reference) == Py_None) return 0;
    return PyDict_GetItemWithError(works,PyTuple_GET_ITEM(prior,0)) == entry;
}

/* Return one for a normal serial group, zero for a generic case, -1 on error. */
static int serial_group(PyObject *raw, PyObject *groups, PyObject *works,
                        PyObject **state, PyObject **prior) {
    if (raw == Py_None) return 0;
    PyObject *id = PyLong_FromVoidPtr(raw);
    if (!id) return -1;
    PyObject *g = PyDict_GetItemWithError(groups,id);
    Py_DECREF(id);
    if (!g) return PyErr_Occurred() ? -1 : 0;
    if (!Py_IS_TYPE(g,&group_type)) return 0;
    WorkGroup *group=(WorkGroup *)g;
    if (PyWeakref_GetObject(group->identity)!=raw || group->promoted) return 0;
    if (group->work_id) {
        WorkRecord *record=(WorkRecord *)group->prior;
        if (!record->waited && PyWeakref_GetObject(record->reference)!=Py_None) {
            if (PyDict_GetItemWithError(works,group->work_id)==group->prior) return 0;
            if (PyErr_Occurred()) return -1;
        }
    } else {
        int pending=pending_or_unknown(group->prior,works);
        if (PyErr_Occurred()) return -1;
        if (pending) return 0;
    }
    *state=Py_NewRef(g);
    *prior=Py_NewRef(group->prior);
    return 1;
}

static int register_serial(PyObject *result, PyObject *record, PyObject *works,
                           PyObject *group, PyObject *prior, PyObject *remember) {
    PyObject *id = PyLong_FromVoidPtr(result);
    if (!id) return -1;
    PyObject *prev = PyDict_GetItemWithError(works,id);
    if (PyErr_Occurred()) { Py_DECREF(id); return -1; }
    const int stale = !prev || (Py_IS_TYPE(prev,&record_type) &&
        PyWeakref_GetObject(((WorkRecord *)prev)->reference) == Py_None);
    WorkGroup *g=(WorkGroup *)group;
    const int unchanged = g->prior==prior && !g->promoted;
    /* Periodically let the adapter sweep dead refs. Replacing a stale
     * id does not grow the table and need not leave the vector path. */
    const Py_ssize_t size = PyDict_Size(works);
    const int sweep = !prev && size >= 128 && size % 64 == 0;
    if (!unchanged || !stale || sweep) {
        Py_DECREF(id);
        PyObject *v[4] = {result,record,group,Py_None};
        PyObject *answer = PyObject_Vectorcall(remember,v,4,NULL);
        if (!answer) return -1;
        Py_DECREF(answer);
        return 0;
    }
    if (PyDict_SetItem(works,id,record)<0) {Py_DECREF(id);return -1;}
    Py_XSETREF(g->work_id,id);
    Py_SETREF(g->prior,Py_NewRef(record));
    ++native_group_inserts;
    return 0;
}

static PyObject *all_reduce(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *names) {
    (void)self;
    if (nargs < 8 || !PyDict_CheckExact(args[2]) || !PyDict_CheckExact(args[3]) || !PyType_Check(args[5])) {
        PyErr_SetString(PyExc_TypeError,"invalid all_reduce context");
        return NULL;
    }
    PyObject *original=args[0], *generic=args[1], *works=args[2], *groups=args[3];
    PyObject *tls=args[4], *work_type=args[5], *deferred=args[6], *remember=args[7];
    args += 8;
    nargs -= 8;
    PyObject *async=nargs>3 ? args[3] : Py_False;
    PyObject *raw=nargs>2 ? args[2] : Py_None;
    for (Py_ssize_t i=0; names && i<PyTuple_GET_SIZE(names); ++i) {
        PyObject *name=PyTuple_GET_ITEM(names,i);
        if (PyUnicode_CompareWithASCIIString(name,"async_op")==0) async=args[nargs+i];
        if (PyUnicode_CompareWithASCIIString(name,"group")==0) raw=args[nargs+i];
    }
    if (async==Py_False) return forward(original,args,nargs,names);
    if (async!=Py_True) return forward(generic,args,nargs,names);
    PyObject *state=NULL, *prior=NULL, *result=NULL;
    PyObject *inflight=NULL, *local=NULL;
    int eligible=serial_group(raw,groups,works,&state,&prior);
    if (eligible<0) goto done;
    if (!eligible) goto generic_call;
    /* Fresh reference to this thread's plain threading.local dictionary.
     * It stays on this C stack frame, never in process or runtime state. */
    local=PyObject_GetAttr(tls,dictionary_name);
    if (!local) goto done;
    if (!PyDict_CheckExact(local)) goto generic_call;
    PyObject *active=PyDict_GetItemWithError(local,active_name);
    if (active && active!=Py_False) goto generic_call;
    if (PyErr_Occurred()) goto done;
    /* Only one vector owner per group. Generic entrants use unique
     * tokens so another thread can never remove this reservation. */
    inflight=Py_NewRef(((WorkGroup *)state)->inflight);
    if (!inflight) goto done;
    if (!PySet_CheckExact(inflight)) {
        Py_CLEAR(inflight);
        PyErr_SetString(PyExc_TypeError, "invalid submission reservations");
        goto done;
    }
    if (PySet_GET_SIZE(inflight)) {
        Py_CLEAR(inflight);
        goto generic_call;
    }
    if (PySet_Add(inflight,Py_None)<0) {
        Py_CLEAR(inflight);
        goto done;
    }
    if (PyDict_SetItem(local,active_name,Py_True)<0) goto done;
    begin_submission(0);
    result=forward(original,args,nargs,names);
    PyObject *work=result ? Py_NewRef(result) : NULL;
    if (work && (PyList_Check(work) || PyTuple_Check(work))) {
        Py_ssize_t length=PyObject_Length(work);
        Py_CLEAR(work);
        if (length==1) work=PySequence_GetItem(result,0);
    }
    Operation key;
    int identified=work && (PyObject *)Py_TYPE(work)!=deferred &&
        PyType_IsSubtype(Py_TYPE(work),(PyTypeObject *)work_type);
    int valid=end_submission(identified ? &key : NULL);
    ++submissions;
    ++serial_submissions;
    PyObject *error=PyErr_GetRaisedException();
    int rc=PyDict_SetItem(local,active_name,Py_False);
    if (error) PyErr_SetRaisedException(error);
    if (rc<0 || error) {
        Py_XDECREF(work);
        Py_CLEAR(result);
        goto done;
    }
    if (identified && valid) {
        PyObject *entry=bind_record(work,key);
        if (!entry || (entry!=Py_None && register_serial(work,entry,works,state,prior,remember)<0))
            Py_CLEAR(result);
        Py_XDECREF(entry);
    }
    Py_XDECREF(work);
    goto done;
generic_call:
    ++generic_submissions;
    result=forward(generic,args,nargs,names);
done:
    if (inflight) {
        /* Keep the launch reserved through registration, even if PyTorch
         * released the GIL and another call completed first. */
        PyObject *raised=PyErr_GetRaisedException();
        if (PySet_Discard(inflight,Py_None)<0) Py_CLEAR(result);
        Py_DECREF(inflight);
        if (raised) PyErr_SetRaisedException(raised);
    }
    Py_XDECREF(local);
    Py_XDECREF(state);
    Py_XDECREF(prior);
    return result;
}

static PyObject *vector_counts(PyObject *self, PyObject *arg) {
    (void)self; (void)arg;
    return Py_BuildValue("{sK,sK,sK,sK}", "native_group_inserts",(unsigned long long)native_group_inserts,"serial_submissions",(unsigned long long)serial_submissions,
        "compact_waits",(unsigned long long)compact_waits,"generic_submissions",(unsigned long long)generic_submissions);
}
