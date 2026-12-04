#!/usr/bin/env python3
"""Export descriptive statistics and scientific figures for the repair cohort."""
from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from PIL import Image,ImageOps

from handgesture.preprocessing import sha256
from handgesture.data import GESTURES,validate_subject_splits,safe_path

GREEN='#168575';ORANGE='#db8625';BLUE='#3474a7';GREY='#64748b'
SPLITS=['train','validation','test'];LABELS=['Train','Validation','Test']


def number(n):return f'{int(n):,}'.replace(',','.')


def save(fig,path):
    fig.savefig(path.with_suffix('.png'),dpi=180,bbox_inches='tight',facecolor='white')
    fig.savefig(path.with_suffix('.svg'),bbox_inches='tight',facecolor='white')
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path,default=Path('results_v2/revision_20261025'))
    parser.add_argument('--output',type=Path,default=Path('reports/revision_20261025/eda'))
    args=parser.parse_args();base=args.base;out=args.output;out.mkdir(parents=True,exist_ok=True)
    source_root=base/'source_data';derived_root=base/'derived_data'
    source_report=json.loads((source_root/'metadata/source_report.json').read_text())
    prep=json.loads((derived_root/'metadata/preparation_report.json').read_text())
    for root,record in [(source_root,source_report),(derived_root,prep)]:
        for name,digest in record['artifact_sha256'].items():
            assert sha256(root/'metadata'/name)==digest,f'Metadata hash mismatch: {name}'
    source=pd.read_csv(source_root/'metadata/manifest.csv')
    accepted=pd.read_csv(derived_root/'metadata/manifest.csv')
    rejected=pd.read_csv(derived_root/'metadata/rejections.csv')
    assert validate_subject_splits(source)
    assert source.sample_id.is_unique and accepted.sample_id.is_unique and rejected.sample_id.is_unique
    assert not set(accepted.sample_id)&set(rejected.sample_id)
    assert set(accepted.sample_id)|set(rejected.sample_id)==set(source.sample_id)
    assert prep['identity']['source_manifest_sha256']==sha256(source_root/'metadata/manifest.csv')
    source['accepted']=source.sample_id.isin(accepted.sample_id)
    source['bbox_area_pct']=source.annotation_bbox.map(lambda s:100*np.prod(json.loads(s)[2:]))
    source['aspect_ratio']=source.width/source.height
    class_counts=source.groupby('gesture').accepted.agg(source='size',accepted='sum').reindex(GESTURES)
    class_counts['rejected']=class_counts.source-class_counts.accepted
    class_counts['coverage_pct']=100*class_counts.accepted/class_counts.source
    split_counts=source.groupby('split').accepted.agg(source='size',accepted='sum').reindex(SPLITS)
    split_counts['rejected']=split_counts.source-split_counts.accepted
    split_counts['source_people']=source.groupby('split').user_id.nunique()
    split_counts['accepted_people']=accepted.groupby('split').user_id.nunique()
    split_counts['coverage_pct']=100*split_counts.accepted/split_counts.source
    coverage=source.groupby(['split','gesture']).accepted.mean().unstack().reindex(index=SPLITS,columns=GESTURES)*100
    class_counts.to_csv(out/'class_counts.csv')
    split_counts.to_csv(out/'split_counts.csv')
    coverage.to_csv(out/'coverage_by_split_class.csv')
    source.groupby(['width','height']).size().rename('images').reset_index().to_csv(out/'image_dimensions.csv',index=False)

    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,
                         'axes.spines.right':False,'axes.titleweight':'bold','axes.labelcolor':'#334155',
                         'text.color':'#213344','axes.edgecolor':'#cbd5e1','figure.facecolor':'white'})
    fig,axes=plt.subplots(2,2,figsize=(15,10.2),constrained_layout=True)
    fig.suptitle(f'Bộ dữ liệu sửa chữa · {number(len(source))} ảnh nguồn · {number(source.user_id.nunique())} người',fontsize=20,fontweight='bold')
    ax=axes[0,0];x=np.arange(6)
    ax.bar(x,class_counts.accepted,color=GREEN,label='Hợp lệ sau detector')
    ax.bar(x,class_counts.rejected,bottom=class_counts.accepted,color=ORANGE,label='Không phát hiện tay')
    for i,r in enumerate(class_counts.itertuples()):ax.text(i,r.source+75,number(r.source),ha='center',fontsize=10)
    ax.set(xticks=x,xticklabels=GESTURES,ylabel='Số ảnh',ylim=(0,6300),title='A. Sáu lớp gần cân bằng trước detector')
    ax.legend(frameon=False,fontsize=9,loc='upper center',ncol=2)
    ax=axes[0,1];x=np.arange(3)
    ax.bar(x,split_counts.accepted,color=GREEN)
    ax.bar(x,split_counts.rejected,bottom=split_counts.accepted,color=ORANGE)
    for i,r in enumerate(split_counts.itertuples()):
        ax.text(i,r.source+350,number(r.source),ha='center',fontweight='bold')
        ax.text(i,r.accepted*.5,number(r.accepted)+' hợp lệ',ha='center',color='white',fontsize=10)
    ax.set(xticks=x,xticklabels=LABELS,ylabel='Số ảnh',ylim=(0,25500),title='B. Phân chia ảnh theo nhóm người')
    ax=axes[1,0]
    ax.imshow(coverage.to_numpy(),vmin=75,vmax=100,cmap='YlGnBu',aspect='auto')
    for i in range(3):
        for j in range(6):
            value=coverage.iloc[i,j]
            ax.text(j,i,f'{value:.1f}%',ha='center',va='center',color='white' if value>91 else '#172d42',fontsize=11)
    ax.set(xticks=np.arange(6),xticklabels=GESTURES,yticks=np.arange(3),yticklabels=LABELS,
           title='C. Coverage detector theo lớp và tập (%)')
    ax.set_xlabel('Hợp lệ / ảnh nguồn cùng lớp; không phải Accuracy')
    ax=axes[1,1];x=np.arange(3);w=.36
    b1=ax.bar(x-w/2,split_counts.source_people,w,color=BLUE,label='Người trong nguồn')
    b2=ax.bar(x+w/2,split_counts.accepted_people,w,color=GREEN,label='Còn ít nhất một ảnh hợp lệ')
    ax.bar_label(b1,labels=[number(v) for v in split_counts.source_people],padding=4,fontsize=10)
    ax.bar_label(b2,labels=[number(v) for v in split_counts.accepted_people],padding=4,fontsize=10)
    ax.set(xticks=x,xticklabels=LABELS,ylabel='Số người',ylim=(0,6200),title='D. Không giao user_id giữa ba tập mới')
    ax.legend(frameon=False,fontsize=9)
    save(fig,out/'01_dataset_overview')

    counts=source.groupby('user_id').size()
    boundaries=[0,1,2,5,10,20,50,np.inf];bucket_labels=['1','2','3–5','6–10','11–20','21–50',f'51–{counts.max()}']
    person_buckets=pd.cut(counts,bins=boundaries,labels=bucket_labels).value_counts(sort=False)
    person_buckets.rename('people').to_csv(out/'images_per_person.csv')
    area_labels=['≤ 1%','1–2%','2–5%','5–10%','10–20%','> 20%']
    source['area_bin']=pd.cut(source.bbox_area_pct,[0,1,2,5,10,20,np.inf],labels=area_labels,include_lowest=True)
    area=source.groupby('area_bin',observed=False).accepted.agg(source='size',accepted='sum')
    area['coverage_pct']=100*area.accepted/area.source
    area.to_csv(out/'bbox_area_coverage.csv')
    fig,axes=plt.subplots(1,3,figsize=(17,5.3),constrained_layout=True)
    fig.suptitle('Đặc điểm ảnh nguồn và độ bao phủ',fontsize=19,fontweight='bold')
    ax=axes[0];bars=ax.bar(bucket_labels,person_buckets,color=BLUE)
    ax.bar_label(bars,labels=[number(v) for v in person_buckets],padding=3,fontsize=9)
    ax.set(xlabel='Số ảnh mỗi người',ylabel='Số người',ylim=(0,person_buckets.max()*1.2),title='A. Số ảnh theo người không cân bằng')
    ax.tick_params(axis='x',rotation=30)
    ax=axes[1]
    ax.hist(source.aspect_ratio,bins=np.linspace(.3,2.4,35),color=BLUE,edgecolor='white')
    ax.set(xlabel='Chiều rộng / chiều cao',ylabel='Số ảnh',title='B. Ảnh giữ tỷ lệ khung nguồn')
    ax=axes[2];x=np.arange(len(area));bars=ax.bar(x,area.coverage_pct,color=GREEN)
    labels=[f'{p:.1f}%\nn={number(n)}' for p,n in zip(area.coverage_pct,area.source)]
    ax.bar_label(bars,labels=labels,padding=5,fontsize=9)
    ax.set(xticks=x,xticklabels=area_labels,xlabel='Diện tích bbox nhãn nguồn / diện tích ảnh',
           ylabel='Coverage detector (%)',ylim=(0,119),title='C. Coverage theo kích thước tay trong ảnh')
    ax.tick_params(axis='x',rotation=30)
    save(fig,out/'02_source_characteristics')

    # Use training images only, deterministically, without selecting on visual quality.
    gallery=[];fig,axes=plt.subplots(3,4,figsize=(14,13),constrained_layout=True)
    fig.suptitle('Ảnh train minh họa · cùng ID trước và sau cắt ROI',fontsize=18,fontweight='bold')
    for index,gesture in enumerate(GESTURES):
        record=accepted.loc[accepted.split.eq('train') & accepted.gesture.eq(gesture)].sample(1,random_state=42).iloc[0]
        original=source.set_index('sample_id').loc[record.sample_id]
        source_path=safe_path(source_root,original.image_path);roi_path=safe_path(derived_root,record.image_path)
        assert sha256(source_path)==original.image_sha256 and sha256(roi_path)==record.image_sha256
        row=index//2;col=(index%2)*2
        with Image.open(source_path) as image:rgb=np.asarray(ImageOps.exif_transpose(image).convert('RGB'))
        with Image.open(roi_path) as image:roi=np.asarray(image.convert('RGB'))
        ax=axes[row,col];ax.imshow(rgb)
        left,top,right,bottom=json.loads(record.roi_bbox)
        ax.add_patch(Rectangle((left,top),right-left,bottom-top,fill=False,edgecolor=ORANGE,linewidth=2))
        ax.set_title(gesture+' · ảnh nguồn',fontsize=12)
        ax=axes[row,col+1];ax.imshow(roi);ax.set_title(gesture+' · ROI từ landmark',fontsize=12)
        gallery.append(dict(gesture=gesture,split='train',sample_id=record.sample_id,
                            source_image_path=original.image_path,roi_image_path=record.image_path))
    for ax in axes.flat:ax.axis('off')
    fig.text(.5,-.007,'Khung cam: vùng ROI do MediaPipe xác định; ảnh minh họa không đại diện toàn bộ phân bố.',ha='center',fontsize=11)
    save(fig,out/'03_training_examples')
    pd.DataFrame(gallery).to_csv(out/'gallery_samples.csv',index=False)
    summary=dict(source_images=len(source),accepted_images=len(accepted),rejected_images=len(rejected),
                 source_people=int(source.user_id.nunique()),accepted_people=int(accepted.user_id.nunique()),
                 coverage_pct=100*len(accepted)/len(source),
                 class_imbalance_ratio=float(class_counts.source.max()/class_counts.source.min()),
                 person_images_median=float(counts.median()),person_images_max=int(counts.max()),
                 person_images_mean=float(counts.mean()),
                 portrait_images=int(source.width.lt(source.height).sum()),
                 landscape_images=int(source.width.gt(source.height).sum()),square_images=int(source.width.eq(source.height).sum()),
                 source_manifest_sha256=sha256(source_root/'metadata/manifest.csv'),
                 derived_manifest_sha256=sha256(derived_root/'metadata/manifest.csv'),
                 gallery_split='train',gallery_seed=42)
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    lines=['# Thống kê bộ dữ liệu sửa chữa','',
           'Nguồn: HaGRID v1 qua bản sample 384p, giữ trường nhìn nguồn; không trộn bộ crop cũ.',
           'Coverage là tỷ lệ tạo được đầu vào hợp lệ, không phải độ chính xác mô hình.','',
           '## Tổng quan','',f"- Nguồn: {number(len(source))} ảnh, {number(source.user_id.nunique())} người.",
           f"- Hợp lệ: {number(len(accepted))}; không phát hiện tay: {number(len(rejected))}; coverage {summary['coverage_pct']:.2f}%.",
           f"- Tỷ lệ lớp lớn nhất/nhỏ nhất trước detector: {summary['class_imbalance_ratio']:.3f}.",
           f"- Số ảnh/người: trung vị {counts.median():.0f}, trung bình {counts.mean():.2f}, tối đa {counts.max()}.",'',
           '| Lớp | Nguồn | Hợp lệ | Bị loại | Coverage |','|---|---:|---:|---:|---:|']
    for name,r in class_counts.iterrows():lines.append(f'| {name} | {number(r.source)} | {number(r.accepted)} | {number(r.rejected)} | {r.coverage_pct:.2f}% |')
    lines+=['','## Hình','',
            '![Phân bố dữ liệu](01_dataset_overview.png)','',
            '![Đặc điểm nguồn](02_source_characteristics.png)','',
            '![Ảnh train minh họa](03_training_examples.png)','',
            '## Giới hạn diễn giải','',
            '- Không giao người giữa ba tập mới không đồng nghĩa test chưa từng xuất hiện trong toàn dự án. Có 1.084/1.115 người test từng xuất hiện trong dữ liệu lịch sử.',
            '- Mỗi người có số ảnh khác nhau; số người và số ảnh cần được báo cáo riêng.',
            '- Quan hệ giữa diện tích bbox và coverage chỉ là thống kê mô tả, chưa chứng minh nguyên nhân thất bại.',
            '- Bbox diện tích lấy từ annotation nguồn; khung cam trong gallery là ROI từ landmark, không phải cùng loại bbox.',
            '- Gallery chỉ lấy train, một ảnh/lớp theo seed42; không lựa ảnh bằng đánh giá đúng/sai của classifier.','']
    (out/'README.md').write_text('\n'.join(lines))
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    print('Class counts:\n'+class_counts.to_string())
    print('Split counts:\n'+split_counts.to_string())
    print('BBox coverage:\n'+area.to_string())


if __name__=='__main__':main()
