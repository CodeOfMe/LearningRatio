import json
import os
import sys
import time
import traceback
from datetime import datetime


def now_str():
    return datetime.now().strftime('%Y-%m-%d %H:%M:%S')


class ExperimentLogger:
    def __init__(self, log_dir, run_name='run', results_dir=None):
        self.log_dir = log_dir
        self.results_dir = results_dir or os.path.join(os.path.dirname(log_dir), 'results')
        os.makedirs(self.log_dir, exist_ok=True)
        os.makedirs(self.results_dir, exist_ok=True)
        self.log_path = os.path.join(self.log_dir, f'{run_name}_log.jsonl')
        self.done_steps = self._scan_done()

    def _scan_done(self):
        done = set()
        if not os.path.exists(self.log_path):
            return done
        with open(self.log_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if rec.get('status') == 'success':
                    done.add(rec.get('step_id'))
        return done

    def log(self, step_id, description, input_params=None, output=None,
            status='success', error=None):
        rec = {
            'step_id': step_id,
            'description': description,
            'input': input_params if input_params is not None else {},
            'output': output if output is not None else {},
            'status': status,  # success / failed
            'error': error if error is not None else None,
            'timestamp': now_str(),
        }
        with open(self.log_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        detail_path = os.path.join(self.results_dir, f'{step_id}.json')
        with open(detail_path, 'w', encoding='utf-8') as f:
            json.dump(rec, f, ensure_ascii=False, indent=2)
        return rec

    def is_done(self, step_id):
        return step_id in self.done_steps


class ResumableRunner:
    def __init__(self, logger):
        self.logger = logger

    def run_tasks(self, tasks, fn):
        succ = fail = skip = 0
        for task in tasks:
            tid = task['task_id']
            if self.logger.is_done(tid):
                skip += 1
                print(f'  [skip] {tid}  (已完成)')
                continue
            try:
                output = fn(task)
                self.logger.log(tid, task.get('description', ''), task, output, 'success')
                succ += 1
                print(f'  [ok]   {tid}')
            except Exception as e:
                err = traceback.format_exc()
                self.logger.log(tid, task.get('description', ''), task, None, 'failed', err)
                fail += 1
                print(f'  [FAIL] {tid}: {e}')
        return {'success': succ, 'failed': fail, 'skipped': skip}
