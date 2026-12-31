"""Second check of formula (34) for Pavia Centre, q = 0.2, 400,000 draws. Usage: python check_pavia_noise.py DATA_FOLDER"""
import numpy as np, sys
A=np.loadtxt(sys.argv[1]+'/pavia_centre_21960x102.csv',delimiter=',',skiprows=1,encoding='utf-8-sig')[:,2:];A=(A-A.mean(0))/A.std(0);w=np.linalg.eigvalsh(A.T@A/len(A));A/=np.sqrt(w[-1]-w[0]);C=A.T@A/len(A)
X=np.linalg.qr(np.random.default_rng(5).standard_normal((30,102,3)))[0][0]
G=-(C@X-X@(X.T@C@X));g2=(G**2).sum();Y=A@X;a=(Y**2).sum(1);V=((A**2).sum(1)-a)@a/len(A)-g2;q=.2;ex=(1/q-1)*g2+V/(32*q)
rr=np.random.default_rng(99);vals=[]
for _ in range(200):
    B=A[rr.integers(len(A),size=(2000,32))];Yb=B@X;E=np.swapaxes(B,1,2)@Yb/32;Gb=-(E-X@(X.T@E));vals.append((((Gb*(rr.random((2000,1,3))<q)/q-G)**2).sum((1,2))).mean())
print('formula',ex,'simulation',np.mean(vals),'standard error',np.std(vals)/np.sqrt(200))
