"""Report formatting fixtures never bypass the full-artifact publication gate."""
from pathlib import Path
import importlib.util
import re

import pandas as pd
import pytest

ROOT=Path(__file__).resolve().parents[1]

def module():
    spec=importlib.util.spec_from_file_location('report_completion',ROOT/'scripts/complete_report_results.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod

def test_missing_artifacts_are_rejected():
    mod=module()
    with pytest.raises(FileNotFoundError):mod.verified_results(Path('/nonexistent/report-test-experiment'))

def test_marker_replacement_rejects_ambiguity():
    mod=module()
    with pytest.raises(ValueError,match='found 2'):
        mod.replace_marker('[CHỜ KẾT QUẢ: a]\n[CHỜ KẾT QUẢ: a]','a','replacement')

def test_in_memory_formatting_preserves_figure_and_table_order(tmp_path):
    # Deliberately synthetic numbers exercise the formatter only, not verification,
    # inference, figures, or the actual report. Nothing here is a measured result.
    mod=module(); runs={};finals={};source={}
    env={'gpu':'TEST GPU','cpu':'TEST CPU','python':'3.11','versions':{'torch':'2.11','torchvision':'0.26','mediapipe':'0.10.21','scikit-learn':'1.6.1'}}
    classes={g:{'precision':.5,'recall':.5,'f1-score':.5,'support':2} for g in mod.LABELS}
    metrics={k:.5 for k in ['accuracy','macro_precision','macro_recall','macro_f1']};metrics['classification_report']=classes
    for seed in [42,43,44]:
        finals[seed]={};source[seed]={}
        for architecture in ['rf','mlp','gap','spatial','mobilenet_v3_small']:
            folder=tmp_path/f'{seed}_{architecture}';folder.mkdir();pd.DataFrame({'epoch':[1,2]}).to_csv(folder/'history.csv',index=False)
            runs[seed,architecture]={'directory':str(folder),'config':{'best_epoch':1},'environment':env,
                'training_time_s':1.,'fit_wall_time_s':2.,'validation_metrics':{'macro_f1':.5},'validation_loss':.5,'artifact_sha256':{'model.pt':'TEST HASH'}}
        for model in mod.MODELS:
            finals[seed][model]={'metrics':metrics,'predictions':pd.DataFrame({'y_true':[0,1],'y_pred':[1,1]})}
            source[seed][model]={'correct':1,'success_source':.5,'macro_recall_source':.5,'source_recall_by_class':{str(i):.5 for i in range(6)}}
    ci={'lower':.4,'upper':.6}
    bootstrap={'models':{m:{k:ci for k in ['accuracy_conditional','macro_f1_conditional','success_source','macro_recall_source']} for m in mod.MODELS},'differences':{'cnn_minus_mlp':{'macro_f1_conditional':{'lower':-.1,'upper':.1}}}}
    benchmark=pd.DataFrame([{'model':m,'scope':s,'samples':200,'p50_ms':1.,'p95_ms':2.} for m in mod.MODELS for s in ['inference_only','source_pipeline_all','source_pipeline_success']])
    report_before=(ROOT/'reports/final/bao_cao_chinh_sua.md').read_text()
    # The published report no longer contains placeholders. Keep a small draft
    # fixture in memory so this test remains valid after publication.
    original='\n\n'.join(
        [f'**Bảng {i}. Fixture.**' for i in range(1,8)]
        + [f'![Hình {i}. Fixture.](fixture_{i}.png)' for i in range(1,6)]
        + ['[CHỜ KẾT QUẢ: Môi trường thực chạy]',
           '[CHỜ KẾT QUẢ: Hình diễn biến huấn luyện]',
           '[CHỜ KẾT QUẢ: Bảng lựa chọn ba ứng viên]',
           '[CHỜ KẾT QUẢ: Accuracy, macro-Precision]',
           '**Bảng 8. Mẫu số đánh giá theo lớp.**',
           '[CHỜ KẾT QUẢ: Precision, Recall, F1 từng lớp]',
           '[CHỜ KẾT QUẢ: Ma trận nhầm lẫn]',
           '[CHỜ KẾT QUẢ: Số ảnh đúng, tỷ lệ đúng]',
           '[CHỜ KẾT QUẢ: Benchmark CPU]',
           'Hình 6 và Hình 7 minh họa hai chế độ.',
           '![Hình 6. Fixture.](fixture_6.png)',
           '![Hình 7. Fixture.](fixture_7.png)',
           'Chưa có đầy đủ kết quả huấn luyện và benchmark của phiên hiện tại được xác minh để kết luận mô hình nào tốt nhất, mức Accuracy nào đã đạt hoặc hệ thống có đáp ứng mốc FPS mục tiêu hay không. Các kết luận về ưu thế mô hình và triển khai camera chỉ được đưa ra sau khi có bằng chứng đúng phiên dữ liệu và checkpoint.'])
    text=mod.populate(original,tmp_path/'figures',runs,{'selected_architecture':'gap'},finals,source,bootstrap,benchmark,{'environment':env})
    assert '[CHỜ KẾT QUẢ:' not in text
    assert 'phụ lục' not in text.lower()
    numbers=[int(x) for x in re.findall(r'^\*\*Bảng (\d+)\.',text,re.M)]
    assert numbers==list(range(1,19))
    numbers=[int(x) for x in re.findall(r'^!\[Hình (\d+)',text,re.M)]
    assert numbers==sorted(numbers)
    assert 'Hình 10 và Hình 11 minh họa' in text
    assert text.index('Hình 6. Loss') < text.index('Hình 7. Chất lượng')
    assert (ROOT/'reports/final/bao_cao_chinh_sua.md').read_text()==report_before
