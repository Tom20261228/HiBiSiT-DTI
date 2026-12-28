"""DTIAM. Reuse author pack and DTI classifier. Never give actual test labels to AutoGluon."""
from common6 import *
sys.path.insert(0,str(U/'DTIAM/code'))
from utils import pack
from adapted.dtifit import fit as original_fit
import autogluon.tabular as ag
def fit(m,ds,tr,va,te,out):
    root=featdir(ds)
    def features(frame):
        def load(col,folder):
            return {i:np.load(root/folder/(i+'.npy'),allow_pickle=False) for i in frame[col].unique()}
        inp=frame[['drug_id','protein_id']].copy()
        inp.columns=['cid','pid']
        inp['label']=frame.Y.astype('int32') if 'Y' in frame else np.nan
        x=pack(inp,load('drug_id','drugs'),load('protein_id','proteins'))
        if 'Y' not in frame:x=x.drop(columns=['y'])
        assert x.shape[0]==len(inp) and np.isfinite(x.values).all()
        return x
    snap(out,stage='training')
    predictor=original_fit(features(tr),features(va),out/'predictor')
    assert predictor.eval_metric.name=='roc_auc'
    detail=dict(AG=ag.__version__,criterion='roc_auc',best=predictor.get_model_best())
    predictor.leaderboard(silent=True).to_csv(out/'leaderboard.csv',index=False)
    frozen(out,detail)
    score=predictor.predict_proba(features(te))[1].to_numpy()
    return score,detail
