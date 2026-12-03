"""Explicit integer I/O and reproducible in-memory audio perturbations."""
import numpy as np
_quantizer_cache = {}


def _native_quantizer(scale, zero_point, shape):
    """Use the installed runtime, including its SIMD/scalar boundary behavior."""
    key=(float(scale),int(zero_point),tuple(shape))
    if key in _quantizer_cache:return _quantizer_cache[key]
    import tensorflow as tf
    import flatbuffers
    from tensorflow.lite.python import schema_py_generated as s
    model=s.ModelT();model.version=3;model.description=b'Explicit external QUANTIZE preprocessing';model.buffers=[s.BufferT()]
    code=s.OperatorCodeT();code.builtinCode=s.BuiltinOperator.QUANTIZE;code.deprecatedBuiltinCode=s.BuiltinOperator.QUANTIZE;code.version=2;model.operatorCodes=[code]
    graph=s.SubGraphT();incoming=s.TensorT();incoming.name=b'features';incoming.shape=list(shape);incoming.type=s.TensorType.FLOAT32;incoming.buffer=0
    outgoing=s.TensorT();outgoing.name=b'int8_features';outgoing.shape=list(shape);outgoing.type=s.TensorType.INT8;outgoing.buffer=0
    affine=s.QuantizationParametersT();affine.scale=[float(scale)];affine.zeroPoint=[int(zero_point)];outgoing.quantization=affine
    graph.tensors=[incoming,outgoing];graph.inputs=[0];graph.outputs=[1]
    operator=s.OperatorT();operator.opcodeIndex=0;operator.inputs=[0];operator.outputs=[1];graph.operators=[operator];model.subgraphs=[graph]
    builder=flatbuffers.Builder(1024);builder.Finish(model.Pack(builder),file_identifier=b'TFL3')
    interpreter=tf.lite.Interpreter(model_content=bytes(builder.Output()),num_threads=1,
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    interpreter.allocate_tensors();_quantizer_cache[key]=interpreter
    return interpreter


def quantize_int8(values, scale, zero_point):
    if not np.isfinite(scale) or scale <= 0 or not isinstance(zero_point, (int, np.integer)) or not -128 <= zero_point <= 127:
        raise ValueError('Invalid int8 affine parameters.')
    values = np.asarray(values)
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite input.')
    x=np.ascontiguousarray(values,dtype=np.float32)
    if not x.size or not np.isfinite(x).all():raise ValueError('Input cannot be represented as finite FP32.')
    interpreter=_native_quantizer(scale,zero_point,x.shape)
    interpreter.set_tensor(0,x);interpreter.invoke();result=interpreter.get_tensor(1)
    low,high=(-128-int(zero_point))*float(scale),(127-int(zero_point))*float(scale)
    outside=int(np.count_nonzero((x.astype(np.float64)<low)|(x.astype(np.float64)>high)))
    return result, {'n_elements': result.size, 'n_outside_grid': outside,
                    'n_at_boundary': int(np.count_nonzero((result == -128) | (result == 127)))}


def dequantize_int8(values, scale, zero_point):
    values = np.asarray(values)
    if values.dtype != np.int8 or not np.isfinite(scale) or scale <= 0 or not -128 <= zero_point <= 127:
        raise ValueError('Invalid int8 output or affine parameters.')
    return (values.astype(np.float32)-np.float32(zero_point))*np.float32(scale)


def extra_noise(audio, source_sha256, seed, snr_db):
    audio = np.asarray(audio)
    if audio.dtype != np.float32 or audio.ndim != 1 or not len(audio) or not np.isfinite(audio).all():
        raise ValueError('Expected finite mono float32 waveform.')
    digest = bytes.fromhex(source_sha256)
    if len(digest) != 32 or snr_db not in (20, 10):
        raise ValueError('Invalid stable identity or undeclared noise condition.')
    signal_power = float(np.mean(audio.astype(np.float64)**2))
    if signal_power == 0:
        return audio.copy(), {'silent_unchanged': True, 'achieved_snr_db': None,
                              'peak_abs': 0.0, 'fraction_outside_pcm_unit_range': 0.0}
    words = np.frombuffer(digest, dtype='<u4').tolist()
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), *words]))
    noise = rng.standard_normal(len(audio))
    alpha = np.sqrt(signal_power/(np.mean(noise*noise)*10**(snr_db/10)))
    mixed = (audio.astype(np.float64)+alpha*noise).astype(np.float32)
    actual_noise = mixed.astype(np.float64)-audio
    achieved = float(10*np.log10(signal_power/np.mean(actual_noise*actual_noise)))
    return mixed, {'silent_unchanged': False, 'achieved_snr_db': achieved,
                   'peak_abs': float(np.max(np.abs(mixed))),
                   'fraction_outside_pcm_unit_range': float(np.mean(np.abs(mixed)>1.0))}


def audio_features(audio, sr):
    """Match fixed common.py, with floating audio kept in memory (no clipping)."""
    import librosa
    import sys
    mel = librosa.feature.melspectrogram(y=audio, sr=sr, n_fft=1024,
                                        hop_length=512, n_mels=128, power=2.0)
    log_mel = (10.0*np.log10(mel+sys.float_info.epsilon))[:,50:250]
    count = log_mel.shape[1]-5+1
    if count < 1:
        raise ValueError('Audio too short.')
    result = np.zeros((count,640))
    for t in range(5):
        result[:,128*t:128*(t+1)] = log_mel[:,t:t+count].T
    return result


class LiteRunner:
    def __init__(self, path, integer):
        import tensorflow as tf
        self.interpreter = tf.lite.Interpreter(model_path=str(path), num_threads=1)
        self.interpreter.allocate_tensors()
        self.input = self.interpreter.get_input_details()[0]
        self.output = self.interpreter.get_output_details()[0]
        self.integer = integer
        expected = np.int8 if integer else np.float32
        if self.input['dtype'] != expected or self.output['dtype'] != expected:
            raise ValueError('Incorrect I/O types.')
        if self.input['shape'].tolist() != [1,640] or self.output['shape'].tolist() != [1,640]:
            raise ValueError('Unexpected input/output shape.')
        if integer and (self.input['quantization'][0] <= 0 or self.output['quantization'][0] <= 0):
            raise ValueError('Missing integer affine parameters.')

    def predict(self, features):
        x = np.asarray(features, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != 640 or not np.isfinite(x).all():
            raise ValueError('Invalid input features.')
        stats = {'n_elements': x.size, 'n_outside_grid': 0, 'n_at_boundary': 0}
        if self.integer:
            x, stats = quantize_int8(x, *self.input['quantization'])
        dtype = np.int8 if self.integer else np.float32
        output = np.empty(features.shape, dtype=dtype)
        for index in range(len(x)):
            self.interpreter.set_tensor(self.input['index'], x[index:index+1])
            self.interpreter.invoke()
            output[index:index+1] = self.interpreter.get_tensor(self.output['index'])
        if self.integer:
            output = dequantize_int8(output, *self.output['quantization'])
        if not np.isfinite(output).all():
            raise ValueError('Nonfinite reconstruction.')
        return output, stats
