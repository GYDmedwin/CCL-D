/* All references live inside their owning Runtime's groups dict. Never keep a
 * borrowed Work or process group pointer across the underlying PyTorch call. */
typedef struct {
    PyObject_HEAD
    PyObject *identity, *inflight, *pending_impl;
    PyObject *prior;      /* None, generic (id, entry), or native WorkRecord */
    PyObject *work_id;    /* held only for a native prior */
    char promoted;
} WorkGroup;

static int group_visit(WorkGroup *g, visitproc visit, void *arg) {
    Py_VISIT(g->identity);
    Py_VISIT(g->inflight);
    Py_VISIT(g->pending_impl);
    Py_VISIT(g->prior);
    Py_VISIT(g->work_id);
    return 0;
}

static int group_clear(WorkGroup *g) {
    Py_CLEAR(g->identity);
    Py_CLEAR(g->inflight);
    Py_CLEAR(g->pending_impl);
    Py_CLEAR(g->prior);
    Py_CLEAR(g->work_id);
    return 0;
}

static void group_dealloc(WorkGroup *g) {
    PyObject_GC_UnTrack(g);
    group_clear(g);
    PyObject_GC_Del(g);
}

/* The old pending() implementation still sees the same pair. No tuple
 * materialization on serial submissions that are followed by a normal wait. */
static PyObject *get_outstanding(WorkGroup *g, void *unused) {
    (void)unused;
    if (g->work_id) return PyTuple_Pack(2, g->work_id, g->prior);
    return Py_NewRef(g->prior);
}

static int set_outstanding(WorkGroup *g, PyObject *value, void *unused) {
    (void)unused;
    if (!value || (value!=Py_None &&
        (!PyTuple_CheckExact(value) || PyTuple_GET_SIZE(value)!=2))) {
        PyErr_SetString(PyExc_TypeError, "invalid pending Work pair");
        return -1;
    }
    Py_CLEAR(g->work_id);
    Py_SETREF(g->prior,Py_NewRef(value));
    return 0;
}

static PyObject *group_pending(PyObject *self, PyObject *works) {
    WorkGroup *g=(WorkGroup *)self;
    PyObject *args[2]={self,works};
    return PyObject_Vectorcall(g->pending_impl,args,2,NULL);
}

static PyMethodDef group_methods[] = {
    {"pending",group_pending,METH_O,NULL}, {NULL}
};
static PyMemberDef group_members[] = {
    {"identity",T_OBJECT_EX,offsetof(WorkGroup,identity),READONLY,NULL},
    {"inflight",T_OBJECT_EX,offsetof(WorkGroup,inflight),READONLY,NULL},
    {"promoted",T_BOOL,offsetof(WorkGroup,promoted),0,NULL}, {NULL}
};
static PyGetSetDef group_getters[] = {
    {"outstanding",(getter)get_outstanding,(setter)set_outstanding,NULL,NULL}, {NULL}
};
static PyTypeObject group_type = {
    PyVarObject_HEAD_INIT(NULL,0)
    .tp_name="_native_fast.WorkGroup", .tp_basicsize=sizeof(WorkGroup),
    .tp_dealloc=(destructor)group_dealloc,
    .tp_members=group_members, .tp_getset=group_getters, .tp_methods=group_methods,
    .tp_flags=Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_GC,
    .tp_traverse=(traverseproc)group_visit, .tp_clear=(inquiry)group_clear
};

static PyObject *group_state(PyObject *self, PyObject *const *args, Py_ssize_t n) {
    (void)self;
    if (n!=2 || !PyCallable_Check(args[1])) {
        PyErr_SetString(PyExc_TypeError,"expected group and pending implementation");
        return NULL;
    }
    PyObject *ref=PyWeakref_NewRef(args[0],NULL);
    if (!ref) return NULL;
    PyObject *inflight=PySet_New(NULL);
    if (!inflight) {Py_DECREF(ref); return NULL;}
    WorkGroup *g=PyObject_GC_New(WorkGroup,&group_type);
    if (!g) {Py_DECREF(ref); Py_DECREF(inflight); return NULL;}
    g->identity=ref;
    g->inflight=inflight;
    g->pending_impl=Py_NewRef(args[1]);
    g->prior=Py_NewRef(Py_None);
    g->work_id=NULL;
    g->promoted=0;
    PyObject_GC_Track(g);
    return (PyObject *)g;
}
