import glob,gzip,struct,collections,csv,sys,os,json
import statistics as st
D,MS=sys.argv[1],sys.argv[2]
cen={r['patient_id']+'_'+r['study_id']:r['center'] for r in csv.DictReader(open(MS))}
rows=[]
for f in glob.glob(os.path.join(D,'*.nii.gz')):
    h=gzip.open(f).read(352); dim=struct.unpack('<8h',h[40:56]); pd=struct.unpack('<8f',h[76:108])
    k=os.path.basename(f)[:-7]; rows.append((k,cen.get(k,'?'),round(pd[1],4),round(pd[2],4),round(pd[3],3),dim[1:4]))
json.dump(rows,open(os.path.join(os.path.dirname(os.path.abspath(sys.argv[0])),'spacing.json'),'w'))
print('n',len(rows),'anisotropic in-plane',sum(abs(a[2]-a[3])>.001 for a in rows))
def q(v,p): v=sorted(v); return v[min(len(v)-1,int(p*len(v)))]
for c in ['ALL']+sorted({r[1] for r in rows}):
    v=[r[2] for r in rows if c in('ALL',r[1])]
    print(c,len(v),'min',min(v),'p5',q(v,.05),'q1',q(v,.25),'med',st.median(v),'q3',q(v,.75),'p95',q(v,.95),'max',max(v),'| crop mm',round(100*min(v),1),round(100*st.median(v),1),round(100*max(v),1))
for x,n in collections.Counter(r[2] for r in rows).most_common(20): print(x,n,round(100*n/len(rows),1))
