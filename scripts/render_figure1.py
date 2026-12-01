#!/usr/bin/env python3
"""Optional: regenerate the publication Figure 1 PDF from the Pixso SVG (frozen, outlined).
The TeX build uses the supplied PDF directly; no Pixso or font installation is required.
"""
from pathlib import Path
import argparse
import cairosvg, pymupdf
from xml.etree import ElementTree as ET
ROOT=Path(__file__).resolve().parents[1]
def render(svg,pdf):
 data=svg.read_bytes()
 xml=ET.fromstring(data)
 assert xml.attrib.get('viewBox')=='0 0 2048 636'
 kinds=[n.tag.split('}')[-1] for n in xml.iter()]
 assert 'image' not in kinds and 'text' not in kinds and kinds.count('path')>300
 raw=cairosvg.svg2pdf(bytestring=data,dpi=72)
 with pymupdf.open(stream=raw,filetype='pdf') as d:
  assert len(d)==1 and tuple(d[0].rect)==(0,0,2048,636)
  assert not d[0].get_images() and not d[0].get_fonts()
  d.set_metadata({'title':'Figure 1. SYMBILIST overview and Hausa development example','creator':'Pixso SVG export, converted from vector paths','producer':'CairoSVG / PyMuPDF','creationDate':'D:20261129000000Z','modDate':'D:20261129000000Z'})
  out=d.tobytes(garbage=4,deflate=True,no_new_id=True)
 pdf.write_bytes(out)
if __name__=='__main__':
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--input',type=Path,default=ROOT/'manuscript/figures/symbilist_overview.svg');ap.add_argument('--output',type=Path,default=ROOT/'manuscript/figures/symbilist_overview.pdf');args=ap.parse_args();render(args.input,args.output)
