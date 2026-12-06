"""Check the finite Fourier representation of the same fixed four-qubit patch maps."""
import argparse
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from offline import CFG, REPLAY, Platform, write
import json


def fourier_control(platform, out):
    # Two data reuploads allow integer frequencies -2 through +2 for each of four inputs.
    order = 5
    nodes = np.array(list(product(2*np.arange(order)/order, repeat=4)))
    frequencies = np.fft.fftfreq(order)*order
    train = platform.part('train')
    positions = np.linspace(0,len(train['issue'])-1,48,dtype=int)
    patches, _, _ = platform.features(train['history'][positions], train['calendar'][positions])
    x = np.tanh((patches-platform.state['center'])/platform.state['spread']).reshape(-1,4)
    draw = np.random.default_rng(CFG['map_seeds'][0]).uniform(-1,1,(256,4))
    x = np.concatenate((x,draw))
    phase = np.exp(1j*np.pi*x[:,:,None]*frequencies)
    report = {}
    for seed in CFG['map_seeds']:
        args = platform.hq.mapping_parameters(seed,platform.model_cfg)
        begin = perf_counter()
        samples = platform.hq.transformed(nodes,'hqcnn',args,platform.circuit,platform.model_cfg['inference_batch_patches'])
        coefficients = np.fft.fftn(samples.reshape(order,order,order,order,-1),axes=(0,1,2,3))/len(nodes)
        offline = perf_counter()-begin
        exact = platform.hq.transformed(x,'hqcnn',args,platform.circuit,platform.model_cfg['inference_batch_patches'])
        functional = np.einsum('pa,pb,pc,pd,abcdo->po',phase[:,0],phase[:,1],phase[:,2],phase[:,3],coefficients,optimize=True)
        error = float(np.max(np.abs(functional-exact)))
        assert error < CFG['tolerance']
        report[str(seed)] = {'max_abs_error':error,'coefficient_setup_s':offline}
    write(out, {'nodes':len(nodes),'test_patch_vectors':len(x),'checked_seeds':report})


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    torch.set_num_threads(CFG['threads'])
    with threadpool_limits(limits=CFG['threads']):
        cfg = json.loads((REPLAY/'settings.json').read_text())
        fourier_control(Platform(cfg),args.output)
