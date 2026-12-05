import onnx,numpy as np,onnxruntime as ort,time,statistics,json,os,sys
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer
ort.preload_dlls();repo='Tamarillo/prompt-complexity-router-small';tok=AutoTokenizer.from_pretrained(repo)
text=('Analiza este sistema distribuido y explica cómo preservar la consistencia durante fallos de red. Compare les compromis entre latence, disponibilité et cohérence. Erkläre die Fehlerbehandlung und entwirf Tests für gleichzeitige Schreibzugriffe. 日本語で復旧手順とデータ損失を防ぐ方法を説明してください。 ')*180
enc=tok(text,truncation=True,max_length=2048,return_tensors='np');assert enc['attention_mask'].sum()==2048
variant=sys.argv[1]
m=onnx.load(hf_hub_download(repo,filename='onnx/model.onnx' if variant=='fp32' else 'onnx/model_fp16.onnx'))
if variant!='fp32':
 m.graph.initializer.append(onnx.numpy_helper.from_array(np.array(2**-11,dtype=np.float16),name='pool_scale_2048'))
 nodes=[]
 for node in m.graph.node:
  if node.name=='/m/ReduceSum':
   nodes.append(onnx.helper.make_node('Mul',[node.input[0],'pool_scale_2048'],['scaled_pool_input']));node.input[0]='scaled_pool_input'
  if node.name=='/m/Div':node=onnx.helper.make_node('Identity',['/m/ReduceSum_output_0'],['/m/Div_output_0'])
  nodes.append(node)
 del m.graph.node[:];m.graph.node.extend(nodes)
o=ort.SessionOptions();o.log_severity_level=0 if os.environ.get('SHOWLOG') else 3
s=ort.InferenceSession(m.SerializeToString(),sess_options=o,providers=['CUDAExecutionProvider','CPUExecutionProvider']);assert s.get_providers()[0]=='CUDAExecutionProvider'
feed={i.name:enc[i.name] for i in s.get_inputs()}
for _ in range(3):out=s.run(None,feed)[0]
t=[]
for _ in range(15):
 a=time.perf_counter();out=s.run(None,feed)[0];t.append((time.perf_counter()-a)*1000)
assert np.isfinite(out).all(),out
p=np.exp(out.astype(np.float64)-out.max());p/=p.sum()
print(json.dumps({'variant':variant,'gemm_options':os.environ.get('ORT_CUDA_GEMM_OPTIONS','default'),'median_ms':round(statistics.median(t),1),'p95_ms':round(float(np.percentile(t,95)),1),'probs':[round(x,5) for x in p[0].tolist()]}),flush=True)
