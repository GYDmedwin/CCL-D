#include <structmember.h>

/* Only weakly retain the Work object. An explicit/host wait still sees the
 * original Python attributes and materializes a key tuple on demand. */
typedef struct {
    PyObject_HEAD
    PyObject *reference;
    Operation key;
    char waited;
    char host_done;
} WorkRecord;

static void work_release(WorkRecord *record) {
    Py_DECREF(record->reference);
    PyObject_Del(record);
}

static PyObject *work_key(WorkRecord *record, void *context) {
    (void)context;
    return Py_BuildValue("(KKi)", (unsigned long long)record->key.comm,
                         (unsigned long long)record->key.op, record->key.rank);
}

static PyMemberDef record_members[] = {
    {"reference", T_OBJECT_EX, offsetof(WorkRecord, reference), READONLY, NULL},
    {"waited", T_BOOL, offsetof(WorkRecord, waited), 0, NULL},
    {"host_done", T_BOOL, offsetof(WorkRecord, host_done), 0, NULL},
    {NULL}
};

static PyGetSetDef record_getters[] = {
    {"key", (getter)work_key, NULL, NULL, NULL}, {NULL}
};

static PyTypeObject record_type = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "_native_fast.WorkRecord",
    .tp_basicsize = sizeof(WorkRecord),
    .tp_dealloc = (destructor)work_release,
    .tp_members = record_members,
    .tp_getset = record_getters,
    .tp_flags = Py_TPFLAGS_DEFAULT
};

static PyObject *bind_record(PyObject *work, Operation key) {
    PyObject *weak = PyWeakref_NewRef(work, NULL);
    if (!weak) {
        if (!PyErr_ExceptionMatches(PyExc_TypeError)) return NULL;
        PyErr_Clear();
        Py_RETURN_NONE;
    }
    WorkRecord *record = PyObject_New(WorkRecord, &record_type);
    if (!record) {
        Py_DECREF(weak);
        return NULL;
    }
    record->reference = weak;
    record->key = key;
    record->waited = record->host_done = 0;
    return (PyObject *)record;
}
