"""Private localhost worker, independent from GUI and MCP adapter lifetimes."""
import argparse
import base64
import hmac
import json
import os
import secrets
import threading
from http.server import BaseHTTPRequestHandler
from local_http import LocalHTTPServer
from pathlib import Path
from urllib.parse import urlsplit,parse_qs

from studio_core import StudioCore, private_write, state_directory
from media_inputs import MAX_REQUEST_BYTES

from app_entry import VERSION


class ProcessLock:
    """One byte-range lock on Windows; flock on POSIX. Released on process death."""
    def __init__(self,path):
        self.path=Path(path);self.file=None
    def acquire(self):
        self.path.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
        self.file=self.path.open('a+b');os.chmod(self.path,0o600)
        self.file.seek(0)
        if self.file.read(1)==b'':self.file.write(b'0');self.file.flush()
        self.file.seek(0)
        try:
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(self.file.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(self.file.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            return True
        except OSError:
            self.file.close();self.file=None;return False
    def close(self):
        if self.file:
            if os.name=='nt':
                import msvcrt
                self.file.seek(0);msvcrt.locking(self.file.fileno(),msvcrt.LK_UNLCK,1)
            else:
                import fcntl
                fcntl.flock(self.file.fileno(),fcntl.LOCK_UN)
            self.file.close();self.file=None


def create_worker_server(core, token, port=0):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def send(self,status,body,kind='application/json; charset=utf-8'):
            raw=body if isinstance(body,bytes) else json.dumps(body,ensure_ascii=False).encode('utf-8')
            self.send_response(status);self.send_header('Content-Type',kind)
            self.send_header('Content-Length',str(len(raw)));self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff');self.end_headers();self.wfile.write(raw)
        def authorized(self):
            allowed={f'127.0.0.1:{self.server.server_port}',f'localhost:{self.server.server_port}'}
            host=self.headers.get('Host','');origin=self.headers.get('Origin')
            if host not in allowed or (origin is not None and origin not in {'http://'+h for h in allowed}):
                self.send(403,{'error':'仅允许本机访问。'});return False
            if not hmac.compare_digest(self.headers.get('Authorization',''),'Bearer '+token):
                self.send(401,{'error':'本机后台认证失败。'});return False
            return True
        def do_GET(self):
            if not self.authorized():return
            try:
                if self.path=='/health':return self.send(200,{'app':'qwen-studio-worker','version':VERSION,'protocol':1,'model_selection':True,'dual_cfg':True,'video':True,'editing':True,'cancel':True,'video_options':True,'llm':True,'workshop':True,'accounts':True})
                if self.path=='/quota':return self.send(200,core.quota())
                if self.path=='/status':return self.send(200,core.status())
                if self.path=='/llm/status':return self.send(200,core.llm_status())
                if self.path=='/workshop':return self.send(200,core.workshop.status())
                if self.path=='/accounts':return self.send(200,core.accounts())
                if urlsplit(self.path).path=='/history':
                    q=parse_qs(urlsplit(self.path).query)
                    return self.send(200,core.store.history(q.get('media_type',['all'])[0],q.get('query',[''])[0],
                        q.get('favorites',['0'])[0]=='1',int(q.get('limit',['24'])[0]),int(q.get('offset',['0'])[0])))
                if self.path.startswith('/inputs/'):
                    from media_inputs import image_kind
                    raw=core.store.read_input(self.path[8:])
                    return self.send(200,raw,'image/'+image_kind(raw))
                if self.path.startswith('/jobs/'):
                    pieces=self.path.split('/')
                    if len(pieces)==3:return self.send(200,core.store.get(pieces[2]))
                    if len(pieces)==4 and pieces[3]=='image':return self.send(200,core.store.image(pieces[2]),'image/png')
                    if len(pieces)==4 and pieces[3]=='video':return self.send(200,core.store.video(pieces[2]),'video/mp4')
                return self.send(404,{'error':'接口不存在。'})
            except (KeyError,FileNotFoundError):return self.send(404,{'error':'任务或作品文件不存在。'})
            except ValueError:return self.send(409,{'error':'任务 ID 无效或图片尚未就绪，请先查询任务。'})
            except Exception:return self.send(500,{'error':'无法读取本机任务。'})
        def stream(self,run):
            """Answer with JSON lines while run(emit) works: progress and chat chunks, then done or error."""
            self.send_response(200);self.send_header('Content-Type','application/x-ndjson; charset=utf-8')
            self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff');self.end_headers()
            lock=threading.Lock();gone=[]
            def emit(event):
                if gone:return
                try:
                    with lock:
                        self.wfile.write((json.dumps(event,ensure_ascii=False)+'\n').encode('utf-8'));self.wfile.flush()
                except OSError:gone.append(True)  # the client left; the kernel finishes the request
            try:emit(dict(run(emit) or {},type='done'))
            except (ValueError,RuntimeError,TimeoutError) as error:
                # Messages from this code base contain no connection URLs; anything else is generic.
                message=str(error)
                emit({'type':'error','message':message if 'http' not in message.lower() else '语言模型请求失败。'})
            except Exception:emit({'type':'error','message':'语言模型请求失败。'})
        def do_POST(self):
            if not self.authorized():return
            try:
                length=int(self.headers.get('Content-Length','0'))
                # Job submissions may carry a reference image and mask.
                limit=MAX_REQUEST_BYTES if self.path in ('/jobs','/video/jobs','/llm/chat','/workshop/start') else 65536
                if not 0<length<=limit:raise ValueError('请求过大或为空。')
                body=json.loads(self.rfile.read(length))
                if not isinstance(body,dict):raise ValueError('请求必须为 JSON 对象。')
                if self.path=='/configure':
                    if isinstance(body.get('config'),dict):
                        core.configure(body['config'],remember=body.get('remember'),api_key=body.get('api_key'))
                    else:core.configure(body)
                    return self.send(200,core.status())
                if self.path.startswith('/jobs/') and self.path.endswith('/cancel'):
                    return self.send(200,core.store.cancel(self.path[6:-7]))
                if self.path.startswith('/history/'):
                    return self.send(200,core.store.edit_history(self.path[9:],body.get('action'),body.get('favorite')))
                if self.path=='/jobs':
                    job=core.submit(body.get('prompt'),body.get('seed',42),body.get('steps'),body.get('request_id'),body.get('model_id'),
                        body.get('size'),body.get('negative_prompt'),body.get('task'),body.get('strength'),body.get('image'),body.get('mask'),body.get('feather'))
                    return self.send(202,job)
                if self.path=='/video/jobs':
                    job=core.submit_video(body.get('prompt'),body.get('seed',42),body.get('steps'),
                        body.get('request_id'),body.get('model_id','wan21-t2v-1.3b'),body.get('frames'),
                        body.get('image'),body.get('negative_prompt'),body.get('size'),body.get('last_image'))
                    return self.send(202,job)
                if self.path in ('/accounts/switch','/accounts/release','/accounts/forget'):
                    user=body.get('user')
                    if not isinstance(user,str) or not user:raise ValueError('请选择账号。')
                    action={'/accounts/switch':core.switch_account,'/accounts/release':core.release_account,'/accounts/forget':core.forget_account}[self.path]
                    try:return self.send(200,action(user))
                    except RuntimeError as error:return self.send(502,{'error':str(error)})
                if self.path=='/llm/prepare':
                    return self.stream(lambda emit:{'model':core.llm_prepare(body.get('name'),body.get('context',8192),body.get('choice'),
                        lambda event:emit({'type':'progress','event':event}),body.get('target','gpu'))})
                if self.path=='/llm/chat':
                    from llm_session import chat_body
                    request=chat_body(body)  # reject a malformed request before streaming starts
                    return self.stream(lambda emit:core.llm_chat(request,lambda chunk:emit({'type':'chunk','chunk':chunk})))
                if self.path=='/llm/stop':
                    try:return self.send(200,core.llm_stop())
                    except ValueError:raise
                    except Exception:return self.send(502,{'error':'没能停止生成，请检查与 Kaggle 的连接。'})
                if self.path=='/workshop/start':return self.send(202,core.workshop_start(body))
                if self.path=='/workshop/stop':return self.send(200,core.workshop.stop(body.get('finish') is True))
                if self.path=='/workshop/keep':return self.send(200,core.workshop_keep(body.get('slug'),body.get('how')))
                if self.path=='/workshop/forget':return self.send(200,core.workshop.forget(body.get('slug')))
                if self.path=='/workshop/unupload':return self.send(200,core.workshop_unupload(body.get('slug')))
                if self.path=='/shutdown':
                    with core.lock:
                        if core.store.pending():return self.send(409,{'error':'队列仍有任务，完成后再停止后台。'})
                        core.stopping.set()
                    self.send(200,{'stopped':True})
                    threading.Thread(target=self.server.shutdown,daemon=True).start()
                    return
                return self.send(404,{'error':'接口不存在。'})
            except KeyError:return self.send(404,{'error':'作品不存在。'})
            except OSError:return self.send(500,{'error':'无法保存本机配置，请检查目录权限。'})
            except (ValueError,TypeError,AttributeError) as error:
                # Validation messages are authored locally and contain no values.
                return self.send(400,{'error':str(error) if type(error) is ValueError else '请求格式有误。'})
            except Exception:return self.send(500,{'error':'本机后台操作失败。'})
    return LocalHTTPServer(('127.0.0.1',port),Handler)


def serve(directory=None,backend_factory=None,keep_alive_minutes=None,on_ready=None):
    directory=Path(directory or state_directory())
    lock=ProcessLock(directory/'worker.lock')
    if not lock.acquire():return
    core=server=None;info_path=directory/'connection.json'
    token=secrets.token_urlsafe(32)
    try:
        core=StudioCore(directory,**({'backend_factory':backend_factory} if backend_factory else {}))
        if keep_alive_minutes is not None and core.config:
            core.configure(dict(core.config,keep_alive_minutes=keep_alive_minutes))
        server=create_worker_server(core,token)
        private_write(info_path,json.dumps({'url':f'http://127.0.0.1:{server.server_port}',
            'token':token,'pid':os.getpid(),'protocol':1}).encode('utf-8'))
        core.start()
        if on_ready:on_ready(core,server)
        try:server.serve_forever()
        except KeyboardInterrupt:pass
    finally:
        if server:server.server_close()
        if core:core.close()
        try:
            if json.loads(info_path.read_text(encoding='utf-8')).get('token')==token:info_path.unlink()
        except (OSError,ValueError):pass
        lock.close()


def main():
    parser=argparse.ArgumentParser(description='CC Media Studio shared local worker')
    parser.add_argument('--state-dir',type=Path)
    parser.add_argument('--keep-alive-minutes',type=int,help='Idle retention in minutes (default: 15; 0 disables auto-release)')
    parser.add_argument('--stop',action='store_true',help='Stop the local worker after all jobs finish; does not stop Kaggle')
    args=parser.parse_args()
    if args.keep_alive_minutes is not None:
        from studio_core import keep_alive_value
        try:os.environ['CC_MEDIA_KEEP_ALIVE_MINUTES']=str(keep_alive_value(args.keep_alive_minutes))
        except ValueError as error:parser.error(str(error))
    if args.stop:
        from studio_client import StudioClient
        client=StudioClient(args.state_dir,autostart=False)
        print(json.dumps(client.shutdown(),ensure_ascii=False))
    else:serve(args.state_dir,keep_alive_minutes=args.keep_alive_minutes)


if __name__=='__main__':main()
