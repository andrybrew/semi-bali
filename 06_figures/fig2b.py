"""Fig. 2 lower panel (revision): illustrative review records grouped into trips and the resulting edge list."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
F={"family":"Liberation Serif","size":9}
W,H=6.3,2.0
fig=plt.figure(figsize=(W,H)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,W); ax.set_ylim(0,H); ax.axis("off")
def table(x0,ytop,cols,widths,rows,rh=0.36,boldfirst=False):
    y=ytop
    allrows=[cols]+rows
    for ri,row in enumerate(allrows):
        x=x0
        for ci,(val,w) in enumerate(zip(row,widths)):
            ax.add_patch(plt.Rectangle((x,y-rh),w,rh,fill=False,lw=0.7))
            ax.text(x+w/2,y-rh/2,val,ha="center",va="center",fontdict=F,linespacing=1.0,
                    weight="bold" if (boldfirst and ci==0 and ri>0) else "normal")
            x+=w
        y-=rh
    return y
ax.text(1.775,H-0.12,"Reviews grouped into trips",ha="center",va="top",fontdict=F,weight="bold")
ax.text(5.125,H-0.12,"Edge list",ha="center",va="top",fontdict=F,weight="bold")
rows=[["User A","Ceking Rice\nTerrace","2020-10-14\n07:41","Trip 1"],
      ["User A","Sacred Monkey\nForest Sanctuary","2020-10-16\n13:48","Trip 1"],
      ["User A","Tanah Lot","2020-11-15\n10:02","Trip 2"]]
table(0.05,H-0.38,["username","location","publishedAtDate","trip"],[0.7,1.2,1.0,0.55],rows,boldfirst=True)
table(4.0,H-0.38,["Source","Target","Weight"],[0.8,1.05,0.4],[["Ceking Rice\nTerrace","Sacred Monkey\nForest Sanctuary","1"]])
ax.annotate("",xy=(3.97,H-0.92),xytext=(3.58,H-0.92),arrowprops=dict(arrowstyle="-|>",lw=0.8,color="black"))
import os; fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)),"fig2b_trips.png"),dpi=300,facecolor="white",bbox_inches="tight",pad_inches=0.03)
