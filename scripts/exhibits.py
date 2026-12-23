"""Create manuscript-numbered exhibits from the verified combined analysis."""
import os
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

REPO = Path(__file__).resolve().parents[1]
RUN = Path(os.environ.get("AUDIT_RUN_DIR", REPO / "analysis/runs/release"))
BOOK = Path(os.environ.get("AUDIT_WORKBOOK", REPO / "analysis/data/FDA_inventory_1295_eligible_1265.xlsx"))
sys.path.insert(0, str(Path(os.environ.get("AUDIT_ANALYSIS_ROOT", REPO / "analysis"))))
from src.reviewed_input import add_reviewed_variables, load_reviewed, positive_flag
from src.stats_metrics import wilson_ci

D, _, _ = add_reviewed_variables(*load_reviewed(BOOK))
N = len(D)
S = RUN / "statistics"
A = RUN / "all_figures"
F = Path(os.environ.get("AUDIT_FIGURE_DIR", REPO / "figures"))
F.mkdir(exist_ok=True)
R = pd.read_excel(A / "P1-reporting_rates.xlsx").set_index("Field")
C = pd.read_csv(S / "record_level_analysis_coding.csv")
DEN = pd.read_csv(S / "analysis_denominators.csv", index_col=0)["value"]
MODELS = pd.concat([pd.read_csv(p) for p in sorted(S.glob("*_corrected.csv"))], ignore_index=True)
CUTS = D["Published_Year"].value_counts().sort_index()
PCCP = D.groupby("Published_Year")["Has_PCCP"].agg(["sum","count"])
QUALITY = ["Opaque", "Sparse", "Moderate", "Rich"]
GET_BANDS = ["Low transparency","Moderate transparency","High transparency"]
blue, teal, gold, red, gray = "#235789", "#117B78", "#AF6C21", "#A83449", "#566575"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,
                     "axes.spines.right":False,"axes.titleweight":"bold","savefig.facecolor":"white",
                     "pdf.fonttype":42})

def panel(ax, letter, title):
    ax.set_title(f"{letter}   {title}", loc="left", fontsize=12, pad=10)

def save(fig, name):
    fig.savefig(F / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=.2)
    fig.savefig(F / f"{name}.pdf", bbox_inches="tight", pad_inches=.2)
    plt.close(fig)

def page(title, size=(11,8)):
    fig, axes = plt.subplots(2,2,layout="constrained",figsize=size)
    fig.suptitle(title, fontsize=17,weight="bold")
    return fig,axes.ravel()

def hbar(ax, labels, values, color=blue):
    y = np.arange(len(labels))
    ax.barh(y,values,color=color)
    ax.set_yticks(y,labels)
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=.2)
    ax.set_axisbelow(True)

def stacked(ax, table, colors):
    left = np.zeros(len(table))
    for col,color in zip(table.columns, colors, strict=True):
        ax.barh(table.index,table[col],left=left,label=col,color=color)
        left += table[col].to_numpy()
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(loc="lower left", bbox_to_anchor=(0,1.04), fontsize=8,ncol=2,frameon=False)
    ax.invert_yaxis()

def graphics(ax,start,end,titles,details):
    ax.axis("off")
    x=np.linspace(start,end,len(titles))
    for i,(location,title,detail) in enumerate(zip(x,titles,details,strict=True)):
        ax.text(location,.53,title+"\n\n"+detail,ha="center",va="center",transform=ax.transAxes,
                bbox={"boxstyle":"round,pad=.8","facecolor":"#EDF4F8","edgecolor":blue},linespacing=1.35)
        if i:
            ax.annotate("",xy=(location-.11,.53),xytext=(x[i-1]+.11,.53),xycoords=ax.transAxes,
                        arrowprops={"arrowstyle":"->","color":gray,"lw":1.5})

def build():
    fig,ax=plt.subplots(figsize=(11,3.1),layout="constrained")
    ax.set_title("Two cross-sectional document audits",loc="left",fontsize=17)
    graphics(ax,.17,.83,["FDA regulatory documents","Parallel comparison","Public imaging datasets"],
        ["1,295 inventory records\n1,265 confirmed eligible\n1,262 GET scores",
        "Reporting, evidence diversity\nand seven proposed\ninvestment priorities",
        "331 datasets\n20 extracted fields\nDataset representativeness"])
    save(fig,"Figure_01")

    fig,axes=page("Public reporting and evidence transparency",(11,9))
    ax=axes[0]; panel(ax,"A","Ordered document quality by pathway")
    a=pd.crosstab(D["Pathway"],D["K1_ordered"],normalize="index").reindex(columns=QUALITY,fill_value=0)
    a.index=[f"{i} (n={sum(D['Pathway'].eq(i)&D['K1_ordered'].notna())})" for i in a.index]
    stacked(ax,a,[gray,blue,teal,gold]); ax.set_title("A   Ordered quality by pathway",loc="left",y=1.30)
    ax=axes[1]; panel(ax,"B","Demographic reporting")
    rr=R.rename(index={"Val Age":"Validation age","Val Sex":"Validation sex","Val Race":"Validation race/ethnicity","Val BMI":"Validation BMI","Val Prevalence":"Validation prevalence","Training Race":"Training race/ethnicity"})
    hbar(ax,rr.index,rr.rate)
    ax.errorbar(rr.rate,np.arange(len(rr)),xerr=[rr.rate-rr.ci_low,rr.ci_high-rr.rate],fmt="none",ecolor="#202B35",capsize=2)
    ax.xaxis.set_major_formatter(PercentFormatter(1)); ax.set_xlim(0,.49);ax.set_xlabel("Share of 1,265 submissions")
    ax=axes[2];panel(ax,"C","Reporting by decision year")
    heat=pd.read_excel(A/"P1_heatmap_data.xlsx",index_col=0).loc[2016:]*100
    m=ax.imshow(heat.T.values,aspect="auto",cmap="Blues",vmin=0,vmax=100)
    ax.set_xticks(range(len(heat)),heat.index,rotation=45)
    ax.set_yticks(range(len(heat.columns)),heat.columns); fig.colorbar(m,ax=ax,label="% of year")
    ax=axes[3];panel(ax,"D","GET bands by pathway")
    a=pd.crosstab(D["Pathway"],D["J4_GET_Band"],normalize="index").reindex(columns=GET_BANDS,fill_value=0)
    a.columns=["Low GET","Moderate GET","High GET"]
    a.index=[f"{i} (n={sum(D['Pathway'].eq(i)&D['J4_GET_Band'].notna())})" for i in a.index]
    stacked(ax,a,[red,gold,teal]);ax.set_title("D   GET bands by pathway",loc="left",y=1.30)
    save(fig,"Figure_02")

    fig,axes=page("Scanner diversity and reporting")
    ax=axes[0];panel(ax,"A","Reported manufacturer counts")
    m=D["F1_Manufacturer_Count"].where(~D["Evidence_limit"]).dropna().astype(int).value_counts().sort_index()
    ax.bar(m.index,m,color=blue);ax.set_xlabel("Manufacturers per submission");ax.set_ylabel(f"Submissions (n={m.sum()})")
    ax=axes[1];panel(ax,"B","Scanner-diversity scores by modality")
    b=D.dropna(subset=["J3_Score"]).groupby("Primary_Modality")["J3_Score"]
    selected=b.size().nlargest(7).index
    ax.boxplot([b.get_group(i) for i in selected],orientation="horizontal",tick_labels=[f"{i} ({len(b.get_group(i))})" for i in selected])
    ax.axvline(3,ls="--",color=red);ax.set_xlim(-.15,5.2);ax.set_xlabel("J3 score")
    ax=axes[2];panel(ax,"C","J3 ≥3 by decision year")
    sc=D.dropna(subset=["J3_Score"]).loc[D["Published_Year"].ge(2016)].groupby("Published_Year")["J3_Score"]
    n=sc.size();q=sc.apply(lambda s:s.ge(3).mean())
    ax.plot(q.index,q,marker="o",color=teal);ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.yaxis.set_major_formatter(PercentFormatter(1)); ax.set_xlabel("Decision year (2026: January to September 29)"); ax.set_ylabel("Share among scored submissions")
    ax=axes[3];panel(ax,"D","Documented manufacturer mentions")
    ct=Counter(m for names in D["Named_test_manufacturers"] for m in names).most_common(8)
    hbar(ax,[k for k,n in ct],[n for k,n in ct]);ax.set_xlabel("Submission–manufacturer mentions")
    save(fig,"Figure_03")

    fig,axes=page("Validation infrastructure and predicate lineage")
    ax=axes[0];panel(ax,"A","Ascertainment of four-site threshold")
    q=C["Multi_Site_Flag"]; hbar(ax,["Four or more","Fewer than four","Unresolved"],[q.eq(1).sum(),q.eq(0).sum(),q.isna().sum()]);ax.set_xlabel("Submissions")
    ax=axes[1];panel(ax,"B","Age of known direct predicates")
    age=D["Predicate_Age"].dropna().astype(int); ax.hist(age,bins=np.arange(age.max()+2)-.5,color=blue)
    ax.set_xlabel("Years");ax.set_ylabel(f"Submissions (n={len(age)})")
    ax=axes[2];panel(ax,"C","Empirical predicate-age distribution")
    x=np.arange(age.max()+1);ax.step(x,[(age>=v).mean() for v in x],where="post",color=teal)
    ax.yaxis.set_major_formatter(PercentFormatter(1));ax.set_xlabel("Age threshold (years)");ax.set_ylabel("Share at or above threshold")
    ax=axes[3];panel(ax,"D","Most frequently named validation countries")
    v=Counter(c for countries in D["Val_Countries_Set"] for c in countries).most_common(7)
    hbar(ax,[x.title() for x,n in v],[n for x,n in v]);ax.set_xlabel("Submission–country mentions")
    save(fig,"Figure_04")

    fig,axes=page("Geographic concentration of documented evidence")
    ax=axes[0];panel(ax,"A","Identifiable geography by source")
    hbar(ax,["Applicant/HQ country","Training countries","Validation countries"],[D["Sponsor_Country"].ne("NR").sum(),D["Train_Countries_Set"].map(bool).sum(),D["Val_Countries_Set"].map(bool).sum()]);ax.set_xlabel("Submissions")
    ax=axes[1];panel(ax,"B","Most frequent applicant/HQ countries")
    h=D.loc[D["Sponsor_Country"].ne("NR"),"Sponsor_Country"].value_counts()
    hbar(ax,[x.title() for x in h.head(7).index],h.head(7));ax.set_xlabel("Submissions")
    ax=axes[2];panel(ax,"C","Applicant/HQ country concentration")
    vals=np.r_[0,h.sort_values().cumsum().values/h.sum()]
    pts=np.linspace(0,1,len(vals));ax.plot(pts,vals,color=blue,lw=2);ax.plot([0,1],[0,1],ls="--",color=gray)
    ax.set(xlabel="Cumulative share of known countries",ylabel="Cumulative share of submissions")
    ax=axes[3];panel(ax,"D","Most frequent training–validation pairs")
    pairs=pd.read_excel(A/"P4_cross_border.xlsx",sheet_name="Bilateral_pairs").head(6)
    labels=[f"{a.title()} → {b.title()}" for a,b in zip(pairs.Train_Country,pairs.Val_Country)]
    hbar(ax,labels,pairs.Count);ax.set_xlabel("Submissions documenting that pair");ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    save(fig,"Figure_05")

    fig,axes=page("Post-market governance and reporting scenarios",(11,9))
    ax=axes[0];panel(ax,"A","Documented PCCP authorization")
    recent=PCCP.loc[2023:];ax.plot(recent.index,recent["sum"]/recent["count"],marker="o",color=teal)
    ax.yaxis.set_major_formatter(PercentFormatter(1));ax.set_xticks(recent.index)
    ax.set_xlabel("Decision year");ax.set_ylabel("Share with ascertainable status")
    ax=axes[1];panel(ax,"B","Public recall-applicability review")
    hbar(ax,["Confirmed applicable","No match in scoped review","Indeterminate or unreported","Outside cleared scope"],
         [D["Recall_Flag"].eq(status).sum() for status in ["Confirmed applicable","No match in scoped review","Indeterminate / unreported","Outside cleared scope"]]);ax.set_xlabel("Submissions")
    ax=axes[2];panel(ax,"C","Proposed adaptive monitoring")
    ax.axis("off")
    for i,(title,body) in enumerate([("Monitor","Track scanner, population and workflow drift"),("Evaluate","Review the signal and validate the planned change"),("Respond","Act within the authorized scope or seek review")]):
        ax.text(.06,.79-i*.30,title,transform=ax.transAxes,color=blue,weight="bold")
        ax.text(.06,.69-i*.30,body,transform=ax.transAxes,fontsize=10)
    ax=axes[3];panel(ax,"D","Post-2020 reporting gaps")
    gaps=pd.read_excel(A/"P7_counterfactual_2020.xlsx").set_index("Field")
    keys=["Training demographics","Val age","E2 Val sex","Val race","E4 Val BMI"]
    hbar(ax,["Training demographics","Validation age","Validation sex","Validation race/ethnicity","Validation BMI"],gaps.loc[keys,"Currently missing"])
    ax.set_xlabel(f"Missing fields among {gaps.iloc[0]['N since 2020']:,} submissions")
    save(fig,"Figure_06")

    fig,ax=plt.subplots(figsize=(10,4.9),layout="constrained")
    ax.set_title("Observed indicators for the seven investment priorities",loc="left",fontsize=16)
    labels,values,ns=roadmap()
    hbar(ax,labels,values,teal)
    for i,(value,detail) in enumerate(zip(values,ns)):
        ax.text(value+.018,i,f"{value:.3f}  ({detail})",va="center",fontsize=9)
    ax.set(xlim=(0,1.30),xlabel="Observed fraction or normalized index")
    ax.set_xticks(np.arange(0,1.01,.2))
    save(fig,"Figure_07")

    from PIL import Image

    def audited_panel(ax, letter, title, filename):
        panel(ax,letter,title)
        with Image.open(A/filename) as im:
            ax.imshow(np.asarray(im.convert("RGB")))
        ax.axis("off")

    fig,axes=plt.subplots(3,1,figsize=(10,10),layout="constrained")
    ax=axes[0];panel(ax,"A","J3 scores by modality")
    group=D.dropna(subset=["J3_Score"]).groupby("Primary_Modality")["J3_Score"]
    top=group.size().nlargest(12).index
    ax.boxplot([group.get_group(i) for i in top],tick_labels=top)
    ax.tick_params(axis="x",labelrotation=30,labelsize=9)
    ax.set_ylabel("J3 score");ax.axhline(3,ls="--",color=red)
    audited_panel(axes[1],"B","Named validation countries","Fig3E_validation_choropleth.png")
    audited_panel(axes[2],"C","Site-type documentation by year","Fig5C_site_types_by_year.png")
    save(fig,"eFigure_01")

    fig,axes=plt.subplots(3,1,figsize=(9,11),layout="constrained")
    for ax,letter,title,filename in zip(axes,"ABC",[
        "Applicant, training and validation co-reporting","Applicant/HQ geography",
        "Training–validation country co-reporting"],
        ["Fig4A_sankey_HQ_train_val.png","Fig5A_HQ_choropleth.png","Fig4B_country_pair_heatmap.png"]):
        audited_panel(ax,letter,title,filename)
    save(fig,"eFigure_02")

    fig,axes=plt.subplots(2,1,figsize=(9,7.5),layout="constrained")
    ax=axes[0];panel(ax,"A","Reporting rates and Wilson 95% intervals")
    ordered=R.sort_values("rate",ascending=False)
    y=np.arange(len(ordered))
    ax.set_yticks(y,ordered.index);ax.invert_yaxis()
    ax.errorbar(ordered.rate,y,xerr=[ordered.rate-ordered.ci_low,ordered.ci_high-ordered.rate],fmt="o",color=blue,capsize=4)
    ax.set_xlim(0,.5);ax.xaxis.set_major_formatter(PercentFormatter(1));ax.set_xlabel("Share of 1,265 submissions")
    audited_panel(axes[1],"B","Site-type documentation by regulatory pathway","Fig5C_site_types_by_pathway.png")
    save(fig,"eFigure_03")

def roadmap():
    demographic=1-R.loc[["Training Age","Training Sex","Training Race","Val Age","Val Race"],"rate"].mean()
    workforce=metric("P5_workforce_equity","HQ Gini")
    return ["1  Demographic fields unreported","2  J3 below the multi-vendor threshold",
            "3  Four-site validation not documented","4  Multicountry validation undocumented",
            "5  Applicant/HQ country Gini","6  PCCP not documented as authorized",
            "7  Mean normalized GET deficit"], [
        demographic,1-D["J3_Score"].dropna().ge(3).mean(),1-C["Multi_Site_Flag"].eq(1).mean(),
        1-metric("P4_cross_border","Cross-border validation"),workforce,
        1-D["Has_PCCP"].mean(),(15-D["J4_Composite_Score"].mean())/15],[
        "n=1,265","n=1,262","n=1,265","n=1,265","known countries","n=1,261","n=1,262"]

def metric(filename,label):
    data=pd.read_excel(A/(filename+".xlsx"),index_col=0)
    return float(data.loc[label,"Value"])

if __name__=="__main__":
    build()
