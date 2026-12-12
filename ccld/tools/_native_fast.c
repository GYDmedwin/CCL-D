#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <dlfcn.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Uses the same lightweight submission/observation ABI as transparent_handoff. */
typedef struct { uint64_t comm, op; int rank; } Operation;
#include "fast_entry.h"
static uint64_t (*begin_submission)(int);
static int (*end_submission)(Operation *);
static uint64_t (*begin_wait)(void);
static uint64_t (*finish_wait)(uint64_t, uint64_t, int, uint64_t, int);
static uint64_t submissions, waits, fallbacks;
static int (*try_finish_implicit)(uint64_t, uint64_t, int, uint64_t);
static uint64_t implicit_checked, implicit_hits;

static PyObject *scope_call(PyObject *module, PyObject *const *argv, Py_ssize_t n) {
    (void)module;
    if ((n != 6 && n != 7) || !PyTuple_Check(argv[1]) || !PyDict_Check(argv[2]) ||
        !PyBool_Check(argv[3]) || !PyType_Check(argv[4])) {
        PyErr_SetString(PyExc_TypeError, "invalid native submission arguments");
        return NULL;
    }
    begin_submission(argv[3] == Py_True);
    PyObject *result = PyObject_Call(argv[0], argv[1], argv[2]);
    Operation key;
    PyObject *work = result ? Py_NewRef(result) : NULL;
    if (work && (PyList_Check(work) || PyTuple_Check(work))) {
        const Py_ssize_t size = PyObject_Length(work);
        Py_CLEAR(work);
        if (size == 1) work = PySequence_GetItem(result, 0);
    }
    const int exact_work = work && (PyObject *)Py_TYPE(work) != argv[5] &&
        PyType_IsSubtype(Py_TYPE(work), (PyTypeObject *)argv[4]);
    const int valid = end_submission(exact_work ? &key : NULL);
    ++submissions;
    if (PyErr_Occurred()) {
        Py_XDECREF(result);
        Py_XDECREF(work);
        return NULL;
    }
    if (!work) work = Py_NewRef(Py_None);
    if (n == 7 && argv[6] == Py_True) {
        PyObject *record = valid && exact_work ? bind_record(work, key) : Py_NewRef(Py_None);
        if (!record) {
            Py_DECREF(result);
            Py_DECREF(work);
            return NULL;
        }
        return Py_BuildValue("NNN", result, work, record);
    }
    PyObject *identity = valid && exact_work
        ? Py_BuildValue("(KKi)", (unsigned long long)key.comm, (unsigned long long)key.op, key.rank)
        : Py_NewRef(Py_None);
    if (!identity) {
        Py_DECREF(result);
        Py_DECREF(work);
        return NULL;
    }
    return Py_BuildValue("NNN", result, work, identity);
}

static PyObject *wait_default(PyObject *module, PyObject *const *argv, Py_ssize_t n) {
    (void)module;
    if (n != 4 || !PyDict_CheckExact(argv[1])) {
        PyErr_SetString(PyExc_TypeError, "invalid native Work.wait arguments");
        return NULL;
    }
    PyObject *original = argv[0], *works = argv[1], *fallback = argv[2], *work = argv[3];
    PyObject *id = PyLong_FromVoidPtr(work);
    if (!id) return NULL;
    PyObject *entry = PyDict_GetItemWithError(works, id);
    if (!entry) {
        Py_DECREF(id);
        return PyErr_Occurred() ? NULL : PyObject_CallOneArg(original, work);
    }

    Py_INCREF(entry);
    unsigned long long comm, op;
    int rank;
    WorkRecord *record = Py_IS_TYPE(entry, &record_type) ? (WorkRecord *)entry : NULL;
    if (record) {
        if (PyWeakref_GetObject(record->reference) != work) {
            Py_DECREF(id);
            Py_DECREF(entry);
            return PyObject_CallOneArg(original, work);
        }
        comm = record->key.comm;
        op = record->key.op;
        rank = record->key.rank;
    } else {
        PyObject *weak = PyObject_GetAttrString(entry, "reference");
        if (!weak || !PyWeakref_CheckRef(weak)) {
            Py_XDECREF(weak);
            Py_DECREF(entry);
            Py_DECREF(id);
            if (!PyErr_Occurred()) PyErr_SetString(PyExc_TypeError, "invalid Work weak reference");
            return NULL;
        }
        const int match = PyWeakref_GetObject(weak) == work;
        Py_DECREF(weak);
        if (!match) {
            Py_DECREF(entry);
            Py_DECREF(id);
            return PyObject_CallOneArg(original, work);
        }

        PyObject *tuple = PyObject_GetAttrString(entry, "key");
        if (!tuple || !PyArg_ParseTuple(tuple, "KKi", &comm, &op, &rank)) {
            Py_XDECREF(tuple);
            Py_DECREF(entry);
            Py_DECREF(id);
            return NULL;
        }
        Py_DECREF(tuple);

    }
    const uint64_t began = begin_wait();
    PyObject *result = PyObject_CallOneArg(original, work);
    int succeeded = result && result != Py_False && PyDict_GetItemWithError(works, id) == entry;
    if (succeeded && record) {
        record->waited = 1;
    } else if (succeeded && PyObject_SetAttrString(entry, "waited", Py_True) < 0) {
        Py_CLEAR(result);
        succeeded = 0;
    }
    Py_DECREF(id);
    Py_DECREF(entry);

    if (succeeded && try_finish_implicit) {
        ++implicit_checked;
        if (try_finish_implicit(comm, op, rank, began)) {
            ++implicit_hits;
            ++waits;
            return result;
        }
    }
    uint64_t generation;
    /* This call may take a tracker lock. Release the GIL as ctypes.CDLL did. */
    Py_BEGIN_ALLOW_THREADS
    generation = finish_wait(comm, op, rank, began, succeeded);
    Py_END_ALLOW_THREADS
    ++waits;
    if (generation && result) {
        ++fallbacks;
        PyObject *reported = PyObject_CallFunction(fallback, "KKiKK", comm, op, rank,
            (unsigned long long)began, (unsigned long long)generation);
        if (!reported) {
            Py_DECREF(result);
            return NULL;
        }
        Py_DECREF(reported);
    }
    if (result && PyErr_Occurred()) Py_CLEAR(result);
    return result;
}

static PyObject *counts(PyObject *module, PyObject *unused) {
    (void)module;
    (void)unused;
    if (try_finish_implicit) {
        return Py_BuildValue("{sK,sK,sK,sK,sK}",
            "scoped_all_reduce", (unsigned long long)submissions,
            "tracked_wait_default", (unsigned long long)waits,
            "python_fallback", (unsigned long long)fallbacks,
            "implicit_checked", (unsigned long long)implicit_checked,
            "implicit_hits", (unsigned long long)implicit_hits);
    }
    return Py_BuildValue("{sK,sK,sK}", "scoped_all_reduce", (unsigned long long)submissions,
        "tracked_wait_default", (unsigned long long)waits,
        "python_fallback", (unsigned long long)fallbacks);
}

#include "work_group.h"
#include "vector.h"
static PyMethodDef methods[] = {
    {"group_state",(PyCFunction)(void(*)(void))group_state,METH_FASTCALL,NULL},
    {"serial_call", (PyCFunction)(void(*)(void))all_reduce, METH_FASTCALL|METH_KEYWORDS, NULL},
    {"vector_wait", (PyCFunction)(void(*)(void))vector_wait, METH_FASTCALL|METH_KEYWORDS, NULL},
    {"as_method", as_method, METH_O, NULL},
    {"vector_counts", vector_counts, METH_NOARGS, NULL},
    {"forget_expired", (PyCFunction)(void(*)(void))forget_expired, METH_FASTCALL, NULL},
    {"scope_call", (PyCFunction)(void(*)(void))scope_call, METH_FASTCALL, NULL},
    {"wait_default", (PyCFunction)(void(*)(void))wait_default, METH_FASTCALL, NULL},
    {"counts", counts, METH_NOARGS, NULL},
    {NULL, NULL, 0, NULL}
};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_native_fast", NULL, -1, methods};

PyMODINIT_FUNC PyInit__native_fast(void) {
    const char *enabled = getenv("CCLD_HANDOFF_INLINE_WAIT");
    if (enabled && strcmp(enabled, "1") == 0) {
        try_finish_implicit = dlsym(RTLD_DEFAULT, "ccldPassiveTryFinishImplicitWait");
    }
    begin_submission = dlsym(RTLD_DEFAULT, "ccldPassiveBeginSubmissionWithShadow");
    end_submission = dlsym(RTLD_DEFAULT, "ccldPassiveEndSubmission");
    begin_wait = dlsym(RTLD_DEFAULT, "ccldPassiveBeginTimedWorkWait");
    finish_wait = dlsym(RTLD_DEFAULT, "ccldPassiveFinishTimedWorkWait");
    if (!begin_submission || !end_submission || !begin_wait || !finish_wait) {
        PyErr_SetString(PyExc_ImportError, "CCL-D shim does not expose the required ABI");
        return NULL;
    }
    active_name=PyUnicode_InternFromString("active");
    dictionary_name=PyUnicode_InternFromString("__dict__");
    if (!active_name || !dictionary_name || PyType_Ready(&group_type)<0) return NULL;
    if (PyType_Ready(&record_type) < 0) return NULL;
    PyObject *created = PyModule_Create(&module);
    if (!created) return NULL;
    if (PyModule_AddObjectRef(created, "WorkRecord", (PyObject *)&record_type) < 0) {
        Py_DECREF(created);
        return NULL;
    }
    return created;
}
