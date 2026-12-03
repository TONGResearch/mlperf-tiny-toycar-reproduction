"""Use the installed TFLite QUANTIZE operator as an integer-I/O oracle."""
import argparse,json,os
from pathlib import Path
parser=argparse.ArgumentParser();parser.add_argument('--run-id',required=True);args=parser.parse_args()
root=Path(__file__).resolve().parents[1];run=root/'runs'/args.run_id;run.mkdir(parents=True,exist_ok=False)
os.environ.update(TF_CPP_MIN_LOG_LEVEL='2',TF_USE_LEGACY_KERAS='1',TF_NUM_INTRAOP_THREADS='1',TF_NUM_INTEROP_THREADS='1',MPLCONFIGDIR=str(root/'cache/matplotlib'))
import numpy as np
import tensorflow as tf
import flatbuffers
from tensorflow.lite.python import schema_py_generated as s
from paired_core import quantize_int8


def oracle(scale,zero_point,shape):
    m=s.ModelT();m.version=3;m.description=b'Quantize runtime oracle';m.buffers=[s.BufferT()]
    c=s.OperatorCodeT();c.builtinCode=s.BuiltinOperator.QUANTIZE;c.deprecatedBuiltinCode=s.BuiltinOperator.QUANTIZE;c.version=2;m.operatorCodes=[c]
    g=s.SubGraphT();a=s.TensorT();a.name=b'input';a.shape=list(shape);a.type=s.TensorType.FLOAT32;a.buffer=0
    b=s.TensorT();b.name=b'output';b.shape=list(shape);b.type=s.TensorType.INT8;b.buffer=0
    q=s.QuantizationParametersT();q.scale=[scale];q.zeroPoint=[zero_point];b.quantization=q
    g.tensors=[a,b];g.inputs=[0];g.outputs=[1];o=s.OperatorT();o.opcodeIndex=0;o.inputs=[0];o.outputs=[1];g.operators=[o];m.subgraphs=[g]
    builder=flatbuffers.Builder(1024);builder.Finish(m.Pack(builder),file_identifier=b'TFL3')
    i=tf.lite.Interpreter(model_content=bytes(builder.Output()),num_threads=1,experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    i.allocate_tensors()
    return i


x=np.array([[-.75,-.25,.25,.75]],np.float32)
i=oracle(.5,-3,x.shape);i.set_tensor(0,x);i.invoke()
gold={'input':x.tolist(),'native_quantize':i.get_tensor(1).tolist(),'current_external':quantize_int8(x,.5,-3)[0].tolist()}
source=root/'runs/20261125_mac-a_paired_conversion_s17_01/summary.json'
parameters=json.loads(source.read_text())['input_quantization'];scale=parameters['scale'];zp=parameters['zero_point']
probe=json.loads((root/'runs/20261125_mac-a_retrained_float_gate_s17_01/probe_manifest.json').read_text())
cache=np.load(root/'data/features/toycar_train_fp32.npy',mmap_mode='r');i=oracle(scale,zp,(196,640))
rows=[]
for item in probe:
    x=np.array(cache[item['row_start']:item['row_stop']]);i.set_tensor(0,x);i.invoke();native=i.get_tensor(1)
    candidates={'current_external':quantize_int8(x,scale,zp)[0]}
    for dtype in [np.float32,np.float64]:
        for method in ['divide','multiply_inverse']:
            scaled=x.astype(dtype)/dtype(scale) if method=='divide' else x.astype(dtype)*dtype(1./scale)
            rounded=np.copysign(np.floor(np.abs(scaled)+dtype(.5)),scaled)
            candidates[f'{dtype.__name__}_{method}_half_away']=np.clip(rounded+zp,-128,127).astype(np.int8)
    rows.append({'recording_id':item['recording_id'],'mismatches':{name:int(np.count_nonzero(value!=native)) for name,value in candidates.items()}})
result={'golden_half_cases':gold,'training_probe_count':len(rows),'elements':len(rows)*196*640,
        'total_mismatches':{name:sum(row['mismatches'][name] for row in rows) for name in rows[0]['mismatches']},'per_recording':rows}
(run/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
