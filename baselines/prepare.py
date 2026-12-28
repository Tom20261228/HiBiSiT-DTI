"""Build local baseline modules from verified inputs, without fetching or executing upstream programs."""
import argparse, ast, csv, difflib, hashlib, json, textwrap
from pathlib import Path
HERE=Path(__file__).resolve().parent
METHODS={
    '3DICE':'3DICE','DrugBAN':'DrugBAN','HyperAttentionDTI':'HyperAttentionDTI',
    'DeepConv-DTI':'DeepConv-DTI','DeepDTA-binary':'DeepDTA','DTIAM':'DTIAM',
    'ConPLex-filtered':'ConPLex','Komet-inductive':'komet','NRLMF-inductive':'PyDTI'}
TARGETS={'DeepConv-DTI':['DeepConvDTI.py'],'DeepDTA':['deepdta.py','datahelper.py'],
         'DTIAM':['dtifit.py'],'ConPLex':['coembed.py','steps.py'],'PyDTI':['nrlmf.py']}
def digest(b):return hashlib.sha256(b).hexdigest()
with (HERE.parent/'docs/baseline_files.csv').open(encoding='utf-8-sig') as f:
    registry={row['member']:row['sha256'] for row in csv.DictReader(f)}
def manifest(repo):
    return {k.split('/',2)[-1]:v for k,v in registry.items()
            if k.startswith(('rerun6/upstream/'+repo+'/','retained3/sources/'+repo+'/'))}
def expected(repo):
    return {'upstream/'+k:v for k,v in manifest(repo).items()} | {
        'adapted/'+n:registry['rerun6/adapted/'+n] for n in TARGETS.get(repo,[])}
def verify(root,method):
    for k,v in expected(METHODS[method]).items():
        if digest((root/k).read_bytes())!=v:raise ValueError('Incorrect file digest: '+k)
def store(path,b):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if path.read_bytes()!=b:raise ValueError('Refusing to overwrite '+str(path))
    else:
        with path.open('xb') as f:f.write(b)
def subset(src,names):
    nodes=ast.parse(src).body
    pick=[ast.get_source_segment(src,x) for x in nodes if getattr(x,'name',None) in names]
    assert len(pick)==len(names)
    return '\n\n'.join(pick)+'\n'

def build(src,root,method):
    repo=METHODS[method]
    U=root/'upstream'
    for key,want in manifest(repo).items():
        p=src/key
        data=p.read_bytes()
        if digest(data)!=want:raise ValueError('Source mismatch: '+key+'. Check revision and line endings.')
        store(U/key,data)
    def save(name,original,text):
        patch=''.join(difflib.unified_diff(original.splitlines(True),text.splitlines(True),
                                           'source/'+name,'adapted/'+name))
        patch_registry=json.loads((HERE/'diff/patches.json').read_text('utf8'))
        if digest(patch.encode('utf8'))!=patch_registry[name+'.diff']:
            raise ValueError('Delta mismatch: '+name)
        compile(text,name,'exec')
        if digest(text.encode())!=registry['rerun6/adapted/'+name]:
            raise ValueError('Adaptation mismatch: '+name)
        store(root/'adapted'/name,text.encode())
        store(root/'diff'/(name+'.diff'),patch.encode('utf8'))
    if repo=='DeepConv-DTI':
        dc=(U/'DeepConv-DTI/DeepConvDTI.py').read_text('utf8')
        new=dc.replace('from keras.optimizers import Adam','from keras.optimizers.legacy import Adam').replace('K.get_session().run(tf.global_variables_initializer())','pass  # Keras 2.15 eager initialization')
        assert 'get_session' not in new and 'optimizers.legacy' in new
        save('DeepConvDTI.py',dc,new)

    if repo=='DeepDTA':
        dta=(U/'DeepDTA/source/run_experiments.py').read_text('utf8')
        fn=subset(dta,['build_combined_categorical'])
        top='import keras\nfrom keras.layers import Input, Embedding, Conv1D, GlobalMaxPooling1D, Dropout, Dense\nfrom keras.models import Model\n'
        code=fn.replace("Dense(1, kernel_initializer='normal')","Dense(1, activation='sigmoid', kernel_initializer='normal')").replace("loss='mean_squared_error', metrics=[cindex_score]","loss='binary_crossentropy'").replace("plot_model(interactionModel, to_file='figures/build_combined_categorical.png')","pass")
        assert 'binary_crossentropy' in code and 'plot_model(' not in code and "Dense(1, activation='sigmoid'" in code
        save('deepdta.py',fn,top+code)
        data=(U/'DeepDTA/source/datahelper.py').read_text('utf8')
        save('datahelper.py',data,data.replace('import matplotlib.pyplot as plt','').replace('from matplotlib.pyplot import cm',''))

    if repo=='PyDTI':
        raw=(U/'PyDTI/nrlmf.py').read_text('utf8')
        x=raw.replace('xrange(','range(').replace('self.intMat1 = (self.cfix-1)*intMat*W + self.ones','self.intMat1 = (self.cfix-1)*intMat*W + W')
        assert '+ W' in x
        save('nrlmf.py',raw,x)

    if repo=='ConPLex':
        con=U/'ConPLex/conplex_dti'
        raw=(con/'model/architectures.py').read_text('utf8')
        use=raw[raw.index('class Cosine('):raw.index('class SimpleCoembeddingSigmoid(')]
        assert 'SimpleCoembeddingNoSigmoid = SimpleCoembedding' in use
        save('coembed.py',use,'import torch\nfrom torch import nn\n'+use)
        fn=subset((con/'cli/train.py').read_text('utf8'),['step','contrastive_step'])
        save('steps.py',fn,'import torch,numpy as np\nfrom torch.autograd import Variable\n'+fn)

    if repo=='DTIAM':
        raw=(U/'DTIAM/code/training_validation.py').read_text('utf8')
        part=textwrap.dedent(raw[raw.index('        predictor = TabularPredictor'):raw.index('        if task == "dta":')])
        assert 'presets=preset' in part
        new=part.replace('eval_metric=eval_metric','eval_metric=eval_metric, path=str(path)').replace('train_data=train_data,','train_data=train_data, tuning_data=validation, ag_args_fit={"num_cpus":4,"num_gpus":0}, keep_only_best=True, save_space=True,')
        save('dtifit.py',part,'from autogluon.tabular import TabularPredictor\ndef fit(train_data,validation,path,eval_metric="roc_auc",ex_model=[],preset=None):\n'+textwrap.indent(new,'    ')+'    return predictor\n')

    verify(root,method)
    print(method, 'verified',len(manifest(repo)),'upstream files and',len(TARGETS.get(repo,[])),'generated modules')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources',type=Path,required=True)
    parser.add_argument('--runtime',type=Path,required=True)
    parser.add_argument('--method',choices=list(METHODS)+['all'],default='all')
    args=parser.parse_args()
    if not __debug__:parser.error('Run without -O')
    for name in (METHODS if args.method=='all' else [args.method]):
        build(args.sources.resolve(),args.runtime.resolve(),name)
