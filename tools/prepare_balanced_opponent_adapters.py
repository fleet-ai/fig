"""Certify the six reviewed calibration adapters without mechanism or model calls."""
import argparse
import json
from pathlib import Path
import shutil
import sys

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO/'src'))
from fig.agent import MutationAgent, file_hash
from fig.execution import CheckRunner
from fig.storage import digest,read,save


def prepare(root,game_root,python):
    inventory=read(root/'inventory.json')
    results=[]
    for row in inventory:
        source=REPO/'examples/balanced_opponents'/row['game']
        entry=read(source/'entry.json');request=read(source/'request-template.json')
        if entry['opportunity_id'] != row['opportunity']['id']:
            raise ValueError('Reviewed adapter belongs to a different frozen mechanism')
        for relative,expected in request['source_artifact_hashes'].items():
            if file_hash(game_root/relative)!=expected:
                raise ValueError(f'Native game artifact changed: {relative}')
        workspace=root/'build'/row['game']/'reviewed-implementation'
        if workspace.exists():
            raise ValueError(f'Refusing to overwrite an existing reviewed adapter: {workspace}')
        workspace.mkdir(parents=True)
        for relative in entry['files']:
            target=workspace/relative;target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source/relative,target)
        request['game_root']=str(game_root);request['request_hash']=digest(request)
        save(workspace/'request.json',request)
        result=MutationAgent(lambda *a:None,CheckRunner(backend='local',python=python,timeout=180)).finish([entry],workspace,game_root,request)
        save(workspace.parent/'manual-certification.json',dict(provider_calls=0,checks=result))
        if not result['finished']:
            raise ValueError(json.dumps(result))
        result=dict(status='implemented',game=row['game'],behavior=row['behavior'],workspace=str(workspace))
        save(workspace.parent/'result.json',result);results.append(result)
    save(root/'build-results.json',results)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--game-root',type=Path,required=True)
    parser.add_argument('--python',required=True)
    args=parser.parse_args();prepare(args.root.resolve(),args.game_root.resolve(),args.python)
