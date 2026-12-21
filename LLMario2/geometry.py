"""GGUF sequence memory hints, independent of model family names."""
from collections import Counter

ARRAY_KEYS=(".attention.head_count_kv",".attention.sliding_window_pattern",".attention.recurrent_layers")

def positive(n):
    return type(n) is int and n>0

def shape(get):
    layers=get("block_count")
    heads=get("attention.head_count")
    if not positive(heads) or not positive(layers) or layers>8192:
        raise ValueError("Incomplete layer geometry")
    width=max(get("attention.key_length"),get("attention.value_length")) or get("embedding_length")//heads
    kv=get("attention.head_count_kv") or heads
    counts=kv if isinstance(kv,list) else [kv]*layers
    # Kimi Delta Attention layers have no KV heads. They keep three
    # convolution histories and one square FP32 state per head instead.
    dim,conv=get("kda.head_dim"),get("ssm.conv_kernel")
    if (isinstance(kv,list) and len(counts)==layers and positive(dim) and positive(conv)
            and all(type(h) is int and h>=0 for h in counts) and 0 in counts and max(counts)>0
            and positive(width) and positive(get("context_length"))):
        groups=Counter(h for h in counts if h)
        return dict(n_layers=layers,n_kv_heads=max(counts),head_dim=width,context_max=get("context_length"),
                    kv_groups=[dict(layers=n,n_kv_heads=h,head_dim=width) for h,n in groups.items()],
                    state_bytes_per_seq=4*counts.count(0)*heads*dim*(3*(conv-1)+dim))
    if len(counts)!=layers or not all(map(positive,counts)) or not positive(width) or not positive(get("context_length")):
        raise ValueError("Incomplete attention geometry")
    result=dict(n_layers=layers,n_kv_heads=max(counts),head_dim=width,context_max=get("context_length"))
    pattern=get("attention.sliding_window_pattern")
    window=get("attention.sliding_window")
    if isinstance(pattern,list) and len(pattern)==layers and positive(window) and all(type(x) is bool for x in pattern):
        local=max(get("attention.key_length_swa"),get("attention.value_length_swa")) or width
        groups=Counter((count,local if short else width,window if short else 0) for count,short in zip(counts,pattern))
        result["kv_groups"]=[dict(layers=n,n_kv_heads=h,head_dim=d,window=w) for (h,d,w),n in groups.items()]
    elif isinstance(kv,list):
        result["kv_groups"]=[dict(layers=n,n_kv_heads=h,head_dim=width) for h,n in Counter(counts).items()]
    interval=get("full_attention_interval")
    state,groups,rank,inner,kernel=[get("ssm."+x) for x in ("state_size","group_count","time_step_rank","inner_size","conv_kernel")]
    if (positive(interval) and interval>1 and layers%interval==0 and not isinstance(kv,list)
        and not get("attention.recurrent_layers") and not get("attention.indexer.key_length")
        and not window and all(map(positive,(state,groups,rank,inner,kernel))) and inner==rank*state):
        full=layers//interval
        result["kv_groups"]=[dict(layers=full,n_kv_heads=kv,head_dim=width)]
        result["state_bytes_per_seq"]=4*(layers-full)*((kernel-1)*(inner+2*groups*state)+rank*state*state)
    return result
