"""Local, per-file Studio preferences. Only validated fields reach workers."""

CHOICES = {
    'chat': ('optimized', 'native'),
    'webFilter': ('default', 'strict', 'moderate', 'off'),
    'evidence': ('sources', 'background'),
    'citations': ('inline', 'cards'),
    'imageFilter': ('strict', 'moderate', 'off'),
    'vision': ('visible', 'native', 'custom'),
    'generation': ('styled', 'exact', 'custom'),
}
TEXT = {'instructions': 4000, 'visionText': 2000, 'generationText': 1000}
DEFAULTS = {**{k:v[0] for k,v in CHOICES.items()}, **dict.fromkeys(TEXT,''),
            'temperature':None, 'limit':None, 'steps':4, 'zSteps':9, 'seed':None}

def profile(values):
    if not isinstance(values,dict) or values.keys()-DEFAULTS.keys():
        raise ValueError('Unknown model preference.')
    p = DEFAULTS | values
    for k,choices in CHOICES.items():
        if p[k] not in choices:
            raise ValueError(f'Choose a valid option for {k}.')
    for k,n in TEXT.items():
        if not isinstance(p[k],str) or len(p[k])>n or '\x00' in p[k]:
            raise ValueError(f'Use up to {n} characters for {k}.')
        p[k] = p[k].strip()
    for k,lo,hi in [('limit',1,131072),('steps',1,8),('zSteps',1,16),('seed',0,2147483647),('temperature',0,2)]:
        x=p[k]
        if x is None and k not in ('steps','zSteps'):continue
        if type(x) not in ((int,float) if k=='temperature' else (int,)) or not lo<=x<=hi:
            raise ValueError(f'Choose {k} between {lo} and {hi}.')
    for key in ('vision','generation'):
        if p[key]=='custom' and not p[key+'Text']:
            raise ValueError(f'Enter custom {key} instructions.')
    return p
