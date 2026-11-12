#!/usr/bin/env python3
"""fine_remat_wrapper への gc/use_dropout の受け渡しを正しく実装するパッチ v2。

 dropout_wrapper_fn = functools.partial(dropout_wrapper, global_config=gc, use_dropout=use_dropout)
 と同じく、fine_remat_wrapper も functools.partial で gc/use_dropout を束縛してから呼ぶ。
 修正: EvoformerIteration.__call__ 内の fine_remat_wrapper 呼び出しを
       partial 化した fine_remat_fn(...) に統一する。
"""
path = '/home/shio/ColabDesign/colabdesign/af/alphafold/model/modules.py'
src = open(path).read()

# EvoformerIteration.__call__ 内で partial を作る
old_partial = '''    dropout_wrapper_fn = functools.partial(
        dropout_wrapper,
        global_config=gc,
        use_dropout=use_dropout)

    safe_key, *sub_keys = safe_key.split(10)
    sub_keys = iter(sub_keys)'''
new_partial = '''    dropout_wrapper_fn = functools.partial(
        dropout_wrapper,
        global_config=gc,
        use_dropout=use_dropout)

    fine_remat_fn = functools.partial(
        fine_remat_wrapper,
        global_config=gc,
        use_dropout=use_dropout)

    safe_key, *sub_keys = safe_key.split(10)
    sub_keys = iter(sub_keys)'''
assert old_partial in src
src = src.replace(old_partial, new_partial, 1)

# EvoformerIteration の __call__ 内（class EvoformerIteration から class EmbeddingsAndEvoformer まで）の
# fine_remat_wrapper( 呼び出しを fine_remat_fn( に置換
start = src.index('class EvoformerIteration(hk.Module):')
end = src.index('class EmbeddingsAndEvoformer(hk.Module):')
seg = src[start:end]
n = seg.count('fine_remat_wrapper(')
seg_new = seg.replace('fine_remat_wrapper(', 'fine_remat_fn(')
src = src[:start] + seg_new + src[end:]
print(f'置換: {n} 個')

open(path, 'w').write(src)
print('done')
