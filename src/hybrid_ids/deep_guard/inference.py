import http.client
import json
from . import prompts as p

def completion(messages, *, port, timeout, model):
    """Only use a local OpenAI-compatible chat endpoint. No redirects or proxy."""
    gen = p.SPEC['generation']
    body = p.encode(dict(model=model, messages=messages, stream=False,
                         temperature=gen['temperature'], max_tokens=gen['max_output_tokens']))
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=timeout)
    try:
        conn.request('POST', '/v1/chat/completions', body.encode(), {'Content-Type': 'application/json'})
        response = conn.getresponse()
        raw = response.read().decode('utf8', errors='replace')
        if response.status != 200:
            if 'out of memory' in raw.lower() or 'oom' in raw.lower():
                raise MemoryError('OOM reported by inference server')
            return dict(text=raw, failure='ENGINE_ERROR')
        doc = json.loads(raw)
        choice = doc['choices'][0]
        reason = choice['finish_reason']
        failure = {'length': 'TRUNCATED', 'stop': None}.get(reason, 'ENGINE_ERROR')
        return dict(text=choice['message']['content'], usage=doc.get('usage'),
                    server_model=doc.get('model'), finish=reason, failure=failure)
    except ConnectionRefusedError as exc:
        raise RuntimeError('Local endpoint unavailable.') from exc
    except TimeoutError:
        return dict(text=None, failure='TIMEOUT')
    except (http.client.HTTPException, OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        return dict(text=None, failure='ENGINE_ERROR', error=type(exc).__name__)
    finally:
        conn.close()
