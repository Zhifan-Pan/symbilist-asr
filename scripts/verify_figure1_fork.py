"""Check the ACTUAL PDF paths against geometry measured on Pixso's editable artboard.
Usage (PyMuPDF): python scripts/verify_figure1_fork.py [paper.pdf]
"""
from pathlib import Path
import argparse,json
import pymupdf as fitz
def locate(page,standalone=False):
    paths=page.get_drawings()
    if standalone:
        bounds=page.rect
    else:
        candidates=[d['rect'] for d in paths if d['rect'].width>500 and d['rect'].height>0 and abs(d['rect'].width/d['rect'].height-2048/636)<.005]
        assert len(candidates)==1,'Could not uniquely locate the wide Figure 1 on page 2'
        bounds=candidates[0]
    scale=bounds.width/2048
    def rel(pt):return ((pt.x-bounds.x0)/scale,(pt.y-bounds.y0)/scale)
    def rgb(d):return tuple(round(c*255) for c in d['color']) if d.get('color') else ()
    frames=sorted([d['rect'] for d in paths if rgb(d)==(189,202,224) and 380<d['rect'].width/scale<600 and abs(d['rect'].height/scale-296)<.1],key=lambda z:z.x0)
    assert len(frames)==4,'Expected four stage frames in Figure 1a'
    left,top=rel(frames[1].tl)
    segments=[]
    for d in paths:
        if rgb(d)!=(53,76,105):continue
        for it in d['items']:
            if it[0]!='l':continue
            x,y=rel(it[1]);xx,yy=rel(it[2])
            if abs(x-xx)<.02 and abs(x-left)<30 and 45<abs(yy-y)<85:
                segments.append((x,y,yy))
    assert len(segments)==2 and abs(segments[0][0]-segments[1][0])<.02
    assert abs(segments[0][1]-segments[1][1])<.02 and (segments[0][2]-segments[0][1])*(segments[1][2]-segments[1][1])<0
    fork=segments[0][0];y_mid=segments[0][1];ys=sorted(s[2] for s in segments)
    return {'panel_origin':[left,top],'fork_x':fork,'fork_inset_board_px':fork-left,'y_relative_to_panel':[y-top for y in [ys[0],y_mid,ys[1]]],'branch_lengths_board_px':[y_mid-ys[0],ys[1]-y_mid],'figure_rect':list(bounds),'scale':scale}
def matches(g,ref):
    assert g['fork_inset_board_px']>0 and abs(g['fork_inset_board_px']-ref['fork_inset_board_px'])<.025,'Branch does not match the editable Pixso board'
    assert max(abs(a-b) for a,b in zip(g['y_relative_to_panel'],ref['y_relative_to_panel']))<.025
    assert abs(g['branch_lengths_board_px'][0]-g['branch_lengths_board_px'][1])<.025
if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('pdf',nargs='?',type=Path,default=root/'submission/main.pdf');ap.add_argument('--reference',type=Path,default=root/'docs/figure1_fork_reference.json')
    args=ap.parse_args();ref=json.loads(args.reference.read_text())
    with fitz.open(args.pdf) as doc:
        assert len(doc)==6;g=locate(doc[1]);matches(g,ref)
    print('Figure 1, panel 2: fork is %.3f board pixels inside, matching the editable Pixso board.' % g['fork_inset_board_px'])
