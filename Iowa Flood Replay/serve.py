"""Run the sealed forecast heads in a local-only sandbox for the historical episode."""
import argparse
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
from threading import Thread
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlencode, urlparse
from urllib.request import urlopen

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch

from replay import ARMS, Platform, ROOT, read, subset, write


class Sandbox:
    def __init__(self, results, dashboard):
        self.cfg = read(ROOT/'settings.json')
        self.platform = Platform(self.cfg)
        self.results = read(results/'replay_summary.json')
        self.cutoffs = self.results['cutoffs'][str(self.cfg['primary_review_budget'])]
        replay = self.platform.part('test')
        issue = pd.to_datetime(replay['issue'], utc=True)
        event_start = pd.Timestamp(self.cfg['event']['start_utc'],tz='UTC')
        event_end = pd.Timestamp(self.cfg['event']['end_utc_exclusive'],tz='UTC')
        self.event = subset(replay,(issue>=event_start)&(issue<event_end))
        self.html = dashboard.read_bytes()

    @lru_cache(maxsize=11)
    def inputs(self,key):
        run = self.results['scenarios'][key]
        return self.platform.input(self.event,self.cfg['scenarios'][run['scenario']],run['seed'])

    def forecast(self,key,index):
        if index < 0 or index >= len(self.event['issue']):
            raise IndexError('Issue outside the historical replay')
        history,age,available = self.inputs(key)
        calendar = self.event['calendar'][index:index+1]
        issue = pd.to_datetime(int(self.event['issue'][index]),utc=True).isoformat()
        newest = history[index,-1]
        response = {'issue_utc':issue,'scenario':key,'stage_ft': float(newest) if np.isfinite(newest) else None,
                    'latest_age_h':int(age[index]),'available':bool(available[index]),'probabilities':{},'flags':{}}
        if not available[index]:
            return response
        x = self.platform.features(history[index:index+1],calendar)
        for arm in ARMS:
            p, _ = self.platform.probability(arm,x,calendar)
            response['probabilities'][arm] = float(p[0])
            response['flags'][arm] = bool(newest<self.platform.level and p[0]>=self.cutoffs[arm])
        return response


def make_server(sandbox,port):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlparse(self.path)
            if url.path == '/':
                self.reply(200,sandbox.html,'text/html; charset=utf-8')
            elif url.path == '/api/forecast':
                query = parse_qs(url.query)
                try:
                    result = sandbox.forecast(query.get('scenario',['nominal'])[0],int(query['index'][0]))
                except (IndexError,KeyError,ValueError):
                    self.reply(400,b'{"error":"Choose an available replay index and scenario"}','application/json')
                else:
                    self.reply(200,json.dumps(result,allow_nan=False).encode(),'application/json')
            else:
                self.reply(404,b'Not found','text/plain')

        def log_message(self,*_):
            pass

        def reply(self,status,body,content_type):
            self.send_response(status)
            self.send_header('Content-Type',content_type)
            self.send_header('Content-Length',str(len(body)))
            self.send_header('Cache-Control','no-store')
            self.end_headers()
            self.wfile.write(body)

    return HTTPServer(('127.0.0.1',port),Handler)


def self_test(sandbox, results, output):
    with make_server(sandbox,0) as server:
        worker = Thread(target=server.serve_forever,daemon=True)
        worker.start()
        url = f'http://127.0.0.1:{server.server_port}'
        checked = abstained = 0
        max_error = 0.0
        try:
            with urlopen(url,timeout=10) as reply:
                assert b'Fort Dodge flood replay' in reply.read()
            with np.load(results/'traces.npz') as traces:
                event = traces['event_mask']
                for scenario in sandbox.results['scenarios']:
                    eligible = traces[f'{scenario}.availability'][event]
                    step = np.r_[np.linspace(0,len(eligible)-1,4,dtype=int),np.flatnonzero(~eligible)[:1]]
                    for i in np.unique(step):
                        params = urlencode({'scenario':scenario,'index':int(i)})
                        with urlopen(f'{url}/api/forecast?{params}',timeout=10) as reply:
                            prediction = json.load(reply)
                        assert prediction['available'] == eligible[i]
                        if eligible[i]:
                            for arm in ARMS:
                                expected = float(traces[f'{scenario}.{arm}.probability'][event][i])
                                actual = prediction['probabilities'][arm]
                                max_error = max(max_error,abs(actual-expected))
                                assert prediction['flags'][arm] == traces[f'{scenario}.{arm}.flag'][event][i]
                        else:
                            assert not prediction['probabilities'] and not prediction['flags']
                            abstained += 1
                        checked += 1
            try:
                urlopen(f'{url}/api/forecast?index=-1',timeout=10)
            except HTTPError as exc:
                assert exc.code == 400
            else:
                raise AssertionError('Invalid endpoint request was accepted')
            assert abstained and max_error < sandbox.cfg['float_absolute_tolerance']
        finally:
            server.shutdown()
            worker.join()
    summary = {'local_http_forecasts_verified':checked,'abstentions_verified':abstained,
               'maximum_absolute_batch_vs_single_probability_difference':max_error,'external_network_required':False}
    write(output,summary)
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=ROOT/'results')
    parser.add_argument('--dashboard',type=Path,default=ROOT/'flood_replay.html')
    parser.add_argument('--port',type=int,default=8765)
    parser.add_argument('--self-test',type=Path)
    args = parser.parse_args()
    cfg = read(ROOT/'settings.json')
    torch.set_num_threads(cfg['threads'])
    with threadpool_limits(limits=cfg['threads']):
        app = Sandbox(args.results,args.dashboard)
        if args.self_test:
            self_test(app,args.results,args.self_test)
        else:
            with make_server(app,args.port) as server:
                print(f'Historical replay listening at http://127.0.0.1:{server.server_port}',flush=True)
                server.serve_forever()
