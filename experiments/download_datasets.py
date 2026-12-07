import concurrent.futures,gzip,hashlib,json,tarfile,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
import argparse
p=argparse.ArgumentParser(description='Download official benchmark archives via public mirrors and verify their published MD5 checksums.')
p.add_argument('--data_dir',type=Path,default=ROOT/'datasets')
p.add_argument('--archive_dir',type=Path,default=ROOT/'dataset_archives')
a=p.parse_args()
jobs=[]
mnist={'train-images-idx3-ubyte.gz':'f68b3c2dcbeaaa9fbdd348bbdeb94873','train-labels-idx1-ubyte.gz':'d53e105ee54ea40749a09fcbcd1e9432','t10k-images-idx3-ubyte.gz':'9fb629c4189551a2d022fa330f9573f3','t10k-labels-idx1-ubyte.gz':'ec29112dd5afa0611ce80d1b7f02629c'}
fashion={'train-images-idx3-ubyte.gz':'8d4fb7e6c68d591d4c3dfef9ec88bf0d','train-labels-idx1-ubyte.gz':'25c81989df183df01b3e8a0aad5dffbe','t10k-images-idx3-ubyte.gz':'bef4ecab320f06d8554ea6380940ec79','t10k-labels-idx1-ubyte.gz':'bb300cfdad3c16e7a12a480ee83cd310'}
for ds,base,files in [('MNIST','https://ossci-datasets.s3.amazonaws.com/mnist/',mnist),('FashionMNIST','https://storage.googleapis.com/tensorflow/tf-keras-datasets/',fashion)]:
 for fn,md5 in files.items():jobs.append((base+fn,a.data_dir/ds/'raw'/fn,md5,'gzip'))
for fn,md5 in [('cifar-10-python.tar.gz','c58f30108f718f92721af3b95e74349a'),('cifar-100-python.tar.gz','eb9058c3a382ffc7106e4002c42a8d85')]:
 jobs.append(('https://storage.googleapis.com/tensorflow/tf-keras-datasets/'+fn,a.archive_dir/fn,md5,'tar'))
def fetch(job):
 url,p,md5,kind=job;p.parent.mkdir(parents=True,exist_ok=True)
 if not p.exists():
  with urllib.request.urlopen(url,timeout=90) as src,p.open('wb') as dst:
   while b:=src.read(1024*1024):dst.write(b)
 assert hashlib.md5(p.read_bytes()).hexdigest()==md5,p
 if kind=='tar':
  with tarfile.open(p) as t:t.extractall(a.data_dir,filter='data')
 else:
  with gzip.open(p) as src,p.with_suffix('').open('wb') as dst:
   while b:=src.read(1024*1024):dst.write(b)
 print('Verified and extracted',p.name,flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:list(ex.map(fetch,jobs))
