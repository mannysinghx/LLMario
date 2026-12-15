import struct,sys
f=open(sys.argv[1],'rb')
def u(fmt): return struct.unpack('<'+fmt,f.read(struct.calcsize('<'+fmt)))[0]
def s(): n=u('Q'); return f.read(n).decode('utf-8','replace')
SZ={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
def val(t):
    if t==8: return s()
    if t==9:
        et=u('I'); n=u('Q')
        if et==8: [s() for _ in range(n)]
        else: f.read(SZ[et]*n)
        return None
    return f.read(SZ[t])
assert f.read(4)==b'GGUF'; u('I'); nt=u('Q'); nk=u('Q')
for _ in range(nk): s(); val(u('I'))
TY={0:('F32',1,4),1:('F16',1,2),8:('Q8_0',32,34),12:('Q4_K',256,144),14:('Q6_K',256,210),13:('Q5_K',256,176),30:('BF16',1,2),2:('Q4_0',32,18),6:('Q5_0',32,22)}
for _ in range(nt):
    name=s(); nd=u('I'); dims=[u('Q') for _ in range(nd)]; t=u('I'); off=u('Q')
    if any(k in name for k in ('token_embd','ple','ngram','per_layer')) and 'blk.' not in name or ('ple' in name):
        n=1
        for d in dims: n*=d
        ty=TY.get(t,(str(t),1,0)); by=n//ty[1]*ty[2]
        print(name,dims,ty[0],f'{by/2**20:.0f} MiB', f'row {dims[0]//ty[1]*ty[2]} B')
