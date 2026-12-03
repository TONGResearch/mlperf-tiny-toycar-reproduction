"""Local tf-keras 2.16 seed-bound shim for Python 3.12.

The legacy library passes 1e9 (an integer-valued float) to Random.randint.
Only its thread-local generator is replaced, preserving the generator state.
No installed files, global random functions, or nonintegral bounds are changed.
"""
import importlib.metadata
import math
import operator
import random


def integer_bound(value):
    if isinstance(value,float):
        if not math.isfinite(value) or not value.is_integer():
            raise ValueError('Only integer-valued legacy float bounds are supported.')
        return int(value)
    return operator.index(value)


class IntegerBoundRandom(random.Random):
    def randint(self,a,b):
        return super().randint(integer_bound(a),integer_bound(b))


def install_legacy_seed_compat():
    version=importlib.metadata.version('tf-keras')
    if version!='2.16.0':
        raise RuntimeError(f'This audited compatibility shim targets tf-keras 2.16.0, got {version}.')
    from tf_keras.src import backend
    existing=getattr(backend._SEED_GENERATOR,'generator',None)
    if existing is None:
        raise RuntimeError('Call tf.keras.utils.set_random_seed before installing the shim.')
    replacement=IntegerBoundRandom()
    replacement.setstate(existing.getstate())
    backend._SEED_GENERATOR.generator=replacement
    return {'library':'tf-keras','version':version,'scope':'thread_local_seed_generator_only',
            'integer_valued_float_bounds_converted':True,'rng_state_preserved':True,
            'installed_package_files_modified':False}
