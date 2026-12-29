"""Run after a shared lease. Generate only the non-evaluation sets named explicitly."""
import sys,torch
from frozen import runtime,SEEDS

@torch.no_grad()
def main(which):
    apps={s:runtime(s) for s in ((101,) if which=="pilot" else SEEDS)}
    from images_r import collect
    if which=="pilot":
        collect(apps,"pilot")
    elif which=="fit":
        for k in ("fit","dev"):
            collect(apps,k)
    else:
        raise ValueError(which)


if __name__=="__main__":
    main(sys.argv[1])
