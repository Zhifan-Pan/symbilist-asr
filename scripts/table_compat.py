"""Legacy single-table CLI names now share the manuscript's canonical evidence renderer."""
from pathlib import Path
import argparse, hashlib, json
import render_evidence as ev
def export(kind):
    ap=argparse.ArgumentParser();ap.add_argument('--inputs','--results',dest='directory',type=Path,default=ev.D)
    ap.add_argument('--output',type=Path,default=ev.OUT/(kind+'.tex'));ap.add_argument('--provenance',type=Path)
    args=ap.parse_args();ev.D=args.directory; source_reader=ev.read; inputs={}
    def trace(stem):
        inputs[stem+'.json']=hashlib.sha256((ev.D/(stem+'.json')).read_bytes()).hexdigest()
        return source_reader(stem)
    ev.read=trace
    render={'main-table':ev.main_table,'cv-table':ev.cv_table,'three-table':ev.three_table}[kind]
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text('\n'.join(render())+'\n')
    if args.provenance:args.provenance.write_text(json.dumps({'table':kind,'input_sha256':inputs},indent=2)+'\n')
