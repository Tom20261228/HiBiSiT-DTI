"""Use original Keras networks; the outer test fold is excluded from callbacks."""
from common6 import *
sys.path.insert(0,str(A/'adapted'))
import tensorflow as tf
from tensorflow import keras
from types import SimpleNamespace
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from sklearn.metrics import average_precision_score
def setup():
    assert tf.config.list_physical_devices('GPU'), 'no TF GPU'
    keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()
def network(m,ds):
    if m=='DeepConv-DTI':
        import DeepConvDTI as dc
        obj=dc.Drug_Target_Prediction(dropout=.2,drug_layers=[128],protein_windows=[10,15,20,25,30],
            filters=64,learning_rate=1e-4,decay=1e-4,fc_layers=[256],prot_vec='Convolution',
            prot_len=2500,activation='elu',drug_len=2048,drug_vec='morgan_fp_r2',protein_layers=[128,64])
        net=obj._Drug_Target_Prediction__model_t
        gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
        def drug(s):return gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(s))
        def prot(s):return keras.utils.pad_sequences([dc.encodeSeq(s,dc.seq_dic)],maxlen=2500)[0]
        return net,drug,prot,15,32
    import datahelper as dh, deepdta
    ns,nt={'davis_v1':(85,1200),'kiba_v1':(100,1000)}[ds]
    cfg=SimpleNamespace(max_smi_len=ns,max_seq_len=nt,charsmiset_size=dh.CHARISOSMILEN,charseqset_size=dh.CHARPROTLEN)
    net=deepdta.build_combined_categorical(cfg,32,4,8)
    def drug(s):
        if not set(s)<=set(dh.CHARISOSMISET):
            k=Chem.MolToSmiles(Chem.MolFromSmiles(s),kekuleSmiles=True)
            assert Chem.MolToSmiles(Chem.MolFromSmiles(k))==Chem.MolToSmiles(Chem.MolFromSmiles(s))
            s=k
        return dh.label_smiles(s,ns,dh.CHARISOSMISET)
    return net,drug,lambda s:dh.label_sequence(s,nt,dh.CHARPROTSET),100,256
def inputs(frame,drug,prot):
    def encode(col,f):
        i,vals=pd.factorize(col,sort=False)
        return np.stack([f(s) for s in vals]).astype('int32')[i]
    return [encode(frame.SMILES,drug),encode(frame.Protein,prot)]
def fit(m,ds,tr,va,te,out):
    setup()
    net,drug,prot,epochs,batch=network(m,ds)
    x=inputs(tr,drug,prot)
    val=inputs(va,drug,prot)
    vy=va.Y.to_numpy(int)
    path=out/'selected.weights.h5'
    def infer(data):
        y=net.predict(data,batch_size=batch,verbose=0)
        return np.asarray(y).reshape(-1)
    class Select(keras.callbacks.Callback):
        best=-1
        at=0
        def on_epoch_end(self,epoch,logs=None):
            score=float(average_precision_score(vy,infer(val)))
            if score>self.best:
                self.best,self.at=score,epoch+1
                self.model.save_weights(path)
            print('epoch',epoch+1,'AP',score,'loss',logs['loss'],flush=True)
            snap(out,stage='validation',epoch=epoch+1,best_AP=self.best,chosen_epoch=self.at)
            if m=='DeepDTA-binary' and epoch+1-self.at>=10:self.model.stop_training=True
    cb=Select()
    net.fit(x,tr.Y.to_numpy('float32'),batch_size=batch,epochs=epochs,verbose=0,shuffle=True,callbacks=[cb])
    net.load_weights(path)
    chosen=dict(epoch=cb.at,validation_AP=cb.best,weights=sha(path),tf=tf.__version__)
    frozen(out,chosen)
    return infer(inputs(te,drug,prot)),chosen
