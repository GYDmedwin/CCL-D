// Optional CPU accelerator for complete, self-contained V1 Ring batches.
// The Python decoder owns all state and validates the first pair of each
// layout. A miss leaves the entire input available to the scalar decoder.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <string.h>
enum { WIDTH=2088, HEAD=296, STRIDE=56, SLOTS=32, LIMIT=1024 };
typedef unsigned char byte;
typedef struct { byte wait[WIDTH], raw[WIDTH]; } Pair;
static uint32_t word(const byte *p) {
    return (uint32_t)p[0] | (uint32_t)p[1]<<8 | (uint32_t)p[2]<<16 | (uint32_t)p[3]<<24;
}
static uint64_t wide(const byte *p) { return word(p) | ((uint64_t)word(p+4)<<32); }

static int next_row(const byte **p, const byte *end, int compact, byte *out) {
    unsigned n=WIDTH;
    if (compact) {
        if (end-*p<2) return 0;
        n=(*p)[0]+256u*(*p)[1];
        *p+=2;
    }
    if (!n || n>WIDTH || end-*p<n) return 0;
    memcpy(out,*p,n);
    memset(out+n,0,WIDTH-n);
    *p+=n;
    return word(out)==0x444c4343u && word(out+4)==1;
}
static int same(const Pair *x,const Pair *y,unsigned n) {
    // Compare static fields and topology, including the witness tags.
    // Supply fresh origin bounds and HIP proof words to Python on each
    // hit. They must never be reused across operations.
    if (memcmp(x->wait,y->wait,24) || memcmp(x->wait+40,y->wait+40,8)
        || memcmp(x->wait+72,y->wait+72,HEAD-72)
        || memcmp(x->raw,y->raw,24) || memcmp(x->raw+48,y->raw+48,16)
        || memcmp(x->raw+72,y->raw+72,8) || memcmp(x->raw+88,y->raw+88,256-88)) return 0;
    for (unsigned i=0;i<n;i++) {
        unsigned j=HEAD+STRIDE*i;
        if (memcmp(x->raw+j,y->raw+j,8) || memcmp(x->wait+j,y->wait+j,8)
            || memcmp(x->wait+j+24,y->wait+j+24,8)) return 0;
    }
    return 1;
}
static int put(PyObject *items,PyObject *value) {
    if (!value) return 0;
    int ok=PyList_Append(items,value)==0;
    Py_DECREF(value);
    return ok;
}
static PyObject *scan(PyObject *self,PyObject *args) {
    PyObject *buffer;
    int compact;
    if (!PyArg_ParseTuple(args,"O!p",&PyBytes_Type,&buffer,&compact)) return NULL;
    const byte *p=(const byte *)PyBytes_AS_STRING(buffer);
    const byte *end=p+PyBytes_GET_SIZE(buffer);
    if (end-p>LIMIT*(WIDTH+2)) Py_RETURN_NONE;
    Pair pair, *layouts=PyMem_Malloc(sizeof(Pair)*SLOTS);
    if (!layouts) return PyErr_NoMemory();
    PyObject *items=PyList_New(0);
    if (!items) { PyMem_Free(layouts);return NULL; }
    // Borrow immutable channel payloads only from tuples already owned
    // by items. Counter and wait bytes change independently. Retain a
    // separate event even when both payloads are identical.
    PyObject *prior[SLOTS]={NULL};
    unsigned size=0,count=0,hits=0;
    uint64_t comm=0, lo=UINT64_MAX, hi=0;
    uint32_t rank=0;
    while (p<end) {
        byte *w=pair.wait,*r=pair.raw;
        if (!next_row(&p,end,compact,w) || ++count>LIMIT) goto miss;
        uint64_t seq=wide(w+24);
        if (count==1) {comm=wide(w+16);rank=word(w+72);}
        if (compact && (wide(w+16)!=comm || word(w+72)!=rank || seq>>63)) goto miss;
        if (seq<lo) lo=seq;
        if (seq>hi) hi=seq;
        if (word(w+8)==2) {
            if (!put(items,PyBytes_FromStringAndSize((char*)w,WIDTH))) goto error;
            continue;
        }
        if (word(w+8)!=7 || !next_row(&p,end,compact,r) || ++count>LIMIT) goto miss;
        unsigned n=word(w+100);
        if (!n || n>SLOTS || n!=word(r+100) || memcmp(w+16,r+16,24)
            || memcmp(w+72,r+72,8) || word(w+12)!=word(r+8)
            || (word(r+8)!=3 && word(r+8)!=4)
            || memcmp(r+232,"ring_wait_v1",sizeof("ring_wait_v1"))) goto miss;
        unsigned k=0;
        while (k<size && !same(layouts+k,&pair,n)) k++;
        if (k==size) {
            if (size==SLOTS) goto miss;
            layouts[size++]=pair;
            if (!put(items,Py_BuildValue("(y#y#)",w,(Py_ssize_t)WIDTH,r,(Py_ssize_t)WIDTH))) goto error;
        } else {
            hits++;
            Py_ssize_t len=(Py_ssize_t)n*STRIDE;
            PyObject *progress=NULL,*wait=NULL,*row;
            if (prior[k]) {
                // n is part of the static header compared in same().
                progress=PyTuple_GET_ITEM(prior[k],6);
                wait=PyTuple_GET_ITEM(prior[k],7);
                if (memcmp(PyBytes_AS_STRING(progress),r+HEAD,len)) progress=NULL;
                if (memcmp(PyBytes_AS_STRING(wait),w+HEAD,len)) wait=NULL;
            }
            if (progress) Py_INCREF(progress);
            else progress=PyBytes_FromStringAndSize((char*)r+HEAD,len);
            if (!progress) goto error;
            if (wait) Py_INCREF(wait);
            else wait=PyBytes_FromStringAndSize((char*)w+HEAD,len);
            if (!wait) {Py_DECREF(progress);goto error;}
            row=Py_BuildValue("(IKKKKKNNy#y#)",k,
                 (unsigned long long)seq,(unsigned long long)wide(r+32),
                 (unsigned long long)wide(r+40),(unsigned long long)wide(r+64),
                 (unsigned long long)wide(r+80),progress,wait,
                 w+48,(Py_ssize_t)24,r+256,(Py_ssize_t)40);
            if (!put(items,row)) goto error;
            prior[k]=row;
        }
    }
    if (!hits) goto miss;
    PyMem_Free(layouts);
    return Py_BuildValue("(KIKKIN)",(unsigned long long)comm,rank,
            (unsigned long long)lo,(unsigned long long)hi,count,items);
miss:
    Py_DECREF(items); PyMem_Free(layouts); Py_RETURN_NONE;
error:
    Py_DECREF(items); PyMem_Free(layouts); return NULL;
}
static PyMethodDef methods[]={{"scan_v2",scan,METH_VARARGS,"Index a batch of V1 Ring pairs."},{NULL}};
static struct PyModuleDef module={PyModuleDef_HEAD_INIT,"_snapshot_batch",NULL,-1,methods};
PyMODINIT_FUNC PyInit__snapshot_batch(void) { return PyModule_Create(&module); }
