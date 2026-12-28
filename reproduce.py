"""Verify archived records and regenerate tables and figures without fitting any model."""
import os,sys,subprocess,hashlib,argparse
from pathlib import Path
here=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,default=here.parent)
    p.add_argument('--output',type=Path,default=Path('reproduced'))
    p.add_argument('--raw',type=Path,help='Directory with KIBA/Y and Davis/Y')
    p.add_argument('--bootstrap',action='store_true',help='Recompute transfer intervals with NumPy and --raw')
    a=p.parse_args()
    if a.bootstrap and not a.raw:p.error('--bootstrap requires --raw')
    if not __debug__:p.error('Run without optimization (-O).')
    root=a.archive.resolve()
    if not (root/'data/input_files.json').is_file():p.error('Point --archive to the extracted reproducibility directory')
    out=a.output.resolve()
    if out==root or any(out.is_relative_to(root/k) for k in ('code','results','data')):
        p.error('Choose a separate output directory')
    for line in (root/'SHA256SUMS').read_text('utf8').splitlines():
        digest,name=line.split('  ',1)
        f=(root/name).resolve()
        assert f.is_relative_to(root) and hashlib.sha256(f.read_bytes()).hexdigest()==digest,name
    os.environ.update(HIBISIT_ARCHIVE=str(root),HIBISIT_OUTPUT=str(out))
    from common import DS
    from verify_data import check_data
    from verify_support import aggregates
    from from_deepdta import convert
    from transfer import audit
    labels={d:convert(d,a.raw/d) for d in DS.values()} if a.raw else None
    check_data(labels=labels)
    for name in ('replay','figures'):
        subprocess.run([sys.executable,'-B',str(here/(name+'.py'))],check=True)
    aggregates()
    audit(labels,a.bootstrap)
    print('All 300 fold metrics and transfer scores checked against source labels.' if labels else
          'Summary replay only. Supply --raw to recompute metrics from individual scores.')
    print('Outputs',out)
if __name__=='__main__':main()
