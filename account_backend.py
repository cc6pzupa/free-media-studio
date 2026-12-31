"""Account/key-only provisioning through Kaggle's public long-running API."""
import json
import os
import re
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit
import requests
if __package__:
    from .session_backend import SessionBackend
else:
    from session_backend import SessionBackend


class KaggleApiError(RuntimeError):
    def __init__(self, status, retry_after=None):
        self.status=status;self.retry_after=retry_after
        super().__init__(f'Kaggle API 操作失败（HTTP {status}）。请检查账号权限、手机号验证和 GPU 额度。')


class AccountBackend:
    mode='account'

    def __init__(self,user,token,dataset=None,notebook_slug='qwen-image-studio',cache_dir=None,http=None,acceleration='auto',machine='gpu'):
        if not re.fullmatch(r'[A-Za-z0-9_-]+',user):raise ValueError('请填写 Kaggle 账号用户名')
        if not isinstance(token,str) or not token.strip():raise ValueError('请填写 Kaggle API Key / Token')
        if not re.fullmatch(r'[A-Za-z0-9_-]+',notebook_slug):raise ValueError('Invalid notebook slug')
        if acceleration not in ('auto','split'):raise ValueError('Invalid acceleration mode')
        if machine not in ('gpu','cpu'):raise ValueError('Invalid machine')
        self.machine=machine;self.cache_dir=cache_dir
        self.acceleration=acceleration
        self.user,self.token=user,token.strip()
        self.dataset=dataset or user+'/qwen-image-t4-assets'
        self.slug=user+'/'+notebook_slug
        self.http=http or requests.Session()
        if self.token.startswith('KGAT_'):self.http.headers['Authorization']='Bearer '+self.token
        else:self.http.auth=(self.user,self.token)
        self.http.headers.update({'Content-Type':'application/json','User-Agent':'qwen-image-studio/1'})
        directory=Path(cache_dir) if cache_dir else Path(os.environ.get('EASY_CONFIG_PATH',str(Path.home()/'.kaggle-qwen-client/settings.json'))).parent/'sessions'
        self.cache_file=directory/(user+'-'+notebook_slug+'.json')
        self.backend=None;self.video_backend=None;self.llm_backend=None;self.workshop=None;self.llm_stops=0;self.lock=threading.Lock()
        self.patient=None  # the thread that waits when Kaggle limits requests
        # A CPU-only session (no GPU quota) for language models, in its own notebook.
        self.cpu=None;self.llm_target='gpu'

    def _call(self,service,method,body,timeout=(20,90)):
        for attempt in range(8):
            try:
                response=self.http.post('https://api.kaggle.com/v1/'+service+'/'+method,json=body,timeout=timeout)
            except requests.RequestException:
                raise RuntimeError('无法连接 Kaggle，请检查网络；没有自动重复提交。') from None
            if response.ok:break
            wait=str(getattr(response,'headers',{}).get('Retry-After') or '')
            error=KaggleApiError(response.status_code,min(120,int(wait)) if wait.isdigit() else None)
            # A 429 was not carried out, so a long job in the background may ask again.
            if response.status_code!=429 or attempt==7 or self.patient!=threading.get_ident():raise error
            time.sleep(max(error.retry_after or 0,min(60,10*(attempt+1))))
        data=response.json()
        if isinstance(data,dict) and isinstance(data.get('code'),int) and data['code']>=400:raise KaggleApiError(data['code'])
        return data

    def _read(self):
        try:return json.loads(self.cache_file.read_text(encoding='utf-8'))
        except (OSError,ValueError):return {}

    def _save(self,data):
        self.cache_file.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
        temporary=self.cache_file.with_suffix('.tmp')
        fd=os.open(temporary,os.O_CREAT|os.O_TRUNC|os.O_WRONLY,0o600)
        with os.fdopen(fd,'w',encoding='utf-8') as f:json.dump(data,f)
        temporary.replace(self.cache_file);os.chmod(self.cache_file,0o600)

    def _ensure_notebook(self):
        try:
            existing=self._call('kernels.KernelsApiService','GetKernel',{'userName':self.user,'kernelSlug':self.slug.split('/')[1]})
            if 'QWEN_STUDIO_MANAGED' not in existing.get('blob',{}).get('source',''):
                raise RuntimeError('同名 Notebook 已存在且不属于本程序。请先为它改名，避免覆盖你的内容。')
            try:
                notebook=json.loads(existing['blob']['source'])
                operation=notebook.get('metadata',{}).get('qwen_studio',{}).get('operation')
                if isinstance(operation,str) and operation.startswith('operations/create-kernel-session/'):
                    return operation
            except (ValueError,TypeError,AttributeError):pass
            return None
        except KaggleApiError as error:
            if error.status not in (403,404):raise
            # Kaggle can hide a missing private slug behind HTTP 403. Confirm
            # absence in the authenticated listing before creating anything.
            listing=self._call('kernels.KernelsApiService','ListKernels',{'user':self.user,'search':self.slug.split('/')[1],'group':'PUBLIC_AND_USERS_PRIVATE','pageSize':100})
            if listing.get('nextPageToken') or any(k.get('ref')==self.slug or k.get('slug')==self.slug.split('/')[1] for k in listing.get('kernels',[])):
                raise RuntimeError('无法安全确认专用 Notebook 不存在，没有覆盖任何内容。') from None
        notebook={'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'}},'cells':[
            {'id':'studio-info','cell_type':'markdown','metadata':{},'source':['# CC Media Studio\nQWEN_STUDIO_MANAGED\n模型首次从 Hugging Face 自动下载；客户端连接后按需加载。']},
            {'id':'studio-ready','cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':["print('CC Media Studio session ready')"]}]}
        data=self._call('kernels.KernelsApiService','SaveKernel',{'slug':self.slug,'newTitle':self.slug.split('/')[1],'text':json.dumps(notebook,ensure_ascii=False),'language':'python','kernelType':'notebook','isPrivate':True,'enableInternet':True,'enableGpu':False,'datasetDataSources':[],'kernelExecutionType':'QUICK_SAVE'})
        if data.get('error') or data.get('invalidDatasetSources'):raise RuntimeError('无法建立专用 Notebook，请检查 Kaggle 账号设置。')

    def _remember_operation(self,operation):
        # A task identifier is not a connection credential. Keep it in the
        # private, program-managed Notebook so a new client can authenticate
        # through GetOperation and recover the living session without a URL.
        existing=self._call('kernels.KernelsApiService','GetKernel',{'userName':self.user,'kernelSlug':self.slug.split('/')[1]})
        raw=existing.get('blob',{}).get('source','')
        if 'QWEN_STUDIO_MANAGED' not in raw:raise RuntimeError('专用 Notebook 标记已改变，没有修改内容。')
        notebook=json.loads(raw)
        notebook.setdefault('metadata',{})['qwen_studio']={'operation':operation}
        result=self._call('kernels.KernelsApiService','SaveKernel',{'slug':self.slug,
            'text':json.dumps(notebook,ensure_ascii=False),'language':'python','kernelType':'notebook',
            'isPrivate':True,'enableInternet':True,'enableGpu':False,'datasetDataSources':[],
            'kernelExecutionType':'QUICK_SAVE'})
        if result.get('error') or result.get('invalidDatasetSources'):raise RuntimeError('无法保存启动任务记录。')

    def _recover_operation(self,operation):
        try:result=self._call('common.OperationsService','GetOperation',{'name':operation})
        except KaggleApiError as error:
            if error.status==404:return None
            raise
        if not result.get('done'):return operation
        if result.get('error'):return None
        url=(result.get('response') or {}).get('jupyterUrl','')
        if not self._valid_connection(url):return None
        try:probe=requests.get(url.rstrip('/')+'/api/kernels',timeout=(10,20))
        except requests.RequestException:
            raise RuntimeError('无法检查 Notebook 中记录的会话，请稍后重试；没有重复申请 GPU。') from None
        if probe.ok:return operation
        if probe.status_code in (403,404,410):return None
        raise RuntimeError('现有 Kaggle 会话暂时无法连接；没有重复申请 GPU。')

    @staticmethod
    def _valid_connection(url):
        parsed=urlsplit(url)
        return parsed.scheme=='https' and parsed.hostname and parsed.hostname.endswith('.jupyter-proxy.kaggle.net') and parsed.path.rstrip('/').endswith('/proxy')

    def _ensure_session(self,progress):
        cached=self._read();url=cached.get('jupyter_url','');expired_operation=None
        if url and self._valid_connection(url):
            try:
                probe=requests.get(url.rstrip('/')+'/api/kernels',timeout=(10,20))
                if probe.ok:
                    progress({'phase':'connecting','message':'已找到运行中的 Kaggle 会话，正在接回模型。'})
                    return url
                if probe.status_code in (403,404,410):
                    expired_operation=cached.get('operation')
                    cached={}
                    self._save({})
                else:
                    raise RuntimeError('现有 Kaggle 会话暂时无法连接，请稍后重试；没有重复申请 GPU。')
            except requests.RequestException:
                raise RuntimeError('无法检查现有 Kaggle 会话，请检查网络后重试；没有重复申请 GPU。') from None
        progress({'phase':'checking','message':'正在准备你的专用 Kaggle Notebook。'})
        recorded_operation=self._ensure_notebook()
        operation=cached.get('operation')
        if not operation and isinstance(recorded_operation,str) and recorded_operation!=expired_operation:
            progress({'phase':'connecting','message':'正在找回专用 Notebook 中记录的运行会话。'})
            operation=self._recover_operation(recorded_operation)
            if operation:self._save({'operation':operation})
        if not operation:
            progress({'phase':'starting','message':'正在申请双 T4 会话，首次启动可能需要排队。'})
            request={'slug':self.slug,'language':'python','kernelType':'notebook','enableInternet':True}
            # Without a machine shape Kaggle starts a CPU session, which uses no GPU quota.
            if self.machine=='gpu':request['machineShape']='NvidiaTeslaT4'
            result=self._call('kernels.KernelsApiService','CreateKernelSession',request)
            operation=result.get('name')
            if not operation:raise RuntimeError('Kaggle 未返回启动任务编号。')
            self._save({'operation':operation})
        deadline=time.monotonic()+1200
        while time.monotonic()<deadline:
            result=self._call('common.OperationsService','GetOperation',{'name':operation})
            if result.get('done'):
                if result.get('error'):
                    self._save({})
                    raise RuntimeError('Kaggle 会话启动失败，请检查 GPU 额度和账号验证。')
                payload=result.get('response') or {}
                # jupyterUrl is the direct Jupyter API/proxy URL. The separate
                # tokenizedJupyterUrl is a frontend handoff URL, not an API base.
                url=payload.get('jupyterUrl') or ''
                if not self._valid_connection(url):raise RuntimeError('Kaggle 未返回有效的会话连接。')
                self._save({'jupyter_url':url,'operation':operation,**({'kernel_session_id':payload['kernelSessionId']} if isinstance(payload.get('kernelSessionId'),int) else {})})
                if recorded_operation!=operation:
                    try:self._remember_operation(operation)
                    except Exception:
                        progress({'phase':'session-warning','message':'启动记录已保存在本机；远端记录暂未保存，请保留本机配置。'})
                progress({'phase':'connected','message':'会话已启动，正在检查模型文件。'})
                return url
            progress({'phase':'queued','message':'Kaggle 正在排队或准备 GPU 环境。'})
            time.sleep(10)
        raise TimeoutError('Kaggle 启动等待超时。再次请求会继续检查同一个启动任务，不会重复申请。')

    def generate(self,prompt,seed=42,steps=None,model_id=None,**options):
        return self.generate_with_progress(prompt,seed,steps,model_id=model_id,**options)

    def generate_with_progress(self,prompt,seed=42,steps=None,progress=None,model_id=None,**options):
        if __package__:
            from .model_registry import model_profile,model_steps
        else:
            from model_registry import model_profile,model_steps
        profile=model_profile(model_id);steps=model_steps(profile["id"],steps)
        notify=progress or (lambda update:None)
        with self.lock:
            started=time.monotonic()
            if self.video_backend is not None:
                self.video_backend.close();self.video_backend=None
            if self.llm_backend is not None:
                self.llm_backend.close();self.llm_backend=None
            if self.backend is not None and getattr(self.backend,"model_id","qwen-image-2.1")!=profile["id"]:
                self.backend.close();self.backend=None
            if self.backend is None or self.backend.session.transport is None:
                url=self._ensure_session(notify)
                self.backend=SessionBackend(self.user,self.dataset,url,asset_mode='auto',
                    cache_handle=self.user+'/'+profile['cache_slug'],api_token=self.token,model_id=profile['id'],acceleration=self.acceleration)
            image,stats=self.backend.generate_with_progress(prompt,seed,steps,notify,**options)
            stats.update(backend='account',request_seconds=round(time.monotonic()-started,2))
            return image,stats

    def generate_video_with_progress(self,prompt,seed=42,steps=None,model_id='wan21-t2v-1.3b',frames=None,progress=None,image=None,negative_prompt=None,size=None,last_image=None):
        from video_registry import validate_video,video_profile
        from video_session import VideoSessionBackend
        params=validate_video(prompt,seed,steps,model_id,frames,image,negative_prompt,size,last_image)
        notify=progress or (lambda event:None)
        with self.lock:
            if self.backend is not None:self.backend.close();self.backend=None
            if self.llm_backend is not None:self.llm_backend.close();self.llm_backend=None
            if self.video_backend is not None and self.video_backend.model_id!=model_id:
                self.video_backend.close();self.video_backend=None
            if self.video_backend is None:
                url=self._ensure_session(notify)
                self.video_backend=VideoSessionBackend(url,model_id,self.acceleration,
                    cache_handle=self.user+'/'+video_profile(model_id)['cache_slug'],api_token=self.token)
            return self.video_backend.generate_with_progress(**params,progress=notify)

    def _llm(self,notify):
        from llm_session import LlmSessionBackend
        if self.backend is not None:self.backend.close();self.backend=None
        if self.video_backend is not None:self.video_backend.close();self.video_backend=None
        if self.llm_backend is None:
            url=self._ensure_session(notify)
            self.llm_backend=LlmSessionBackend(url)
        return self.llm_backend

    def _cpu(self):
        if self.cpu is None:
            self.cpu=AccountBackend(self.user,self.token,self.dataset,notebook_slug='cc-media-cpu',cache_dir=self.cache_dir,machine='cpu')
        return self.cpu

    def llm_prepare(self,name,context=8192,choice=None,progress=None,target='gpu'):
        """Find, download and load the best build of a language model, on the GPU
        session or (target='cpu') on a CPU-only session that uses no GPU quota."""
        if target not in ('gpu','cpu'):raise ValueError('target 需为 gpu 或 cpu。')
        if target=='cpu' and self.machine=='gpu':
            # Its own lock: a CPU chat never waits for an image or video job.
            info=self._cpu().llm_prepare(name,context,choice,progress)
            self.llm_target='cpu'
            return info
        notify=progress or (lambda event:None)
        with self.lock:
            started=time.monotonic()
            if name.startswith('workshop/'):self._fetch_saved(name[9:],notify)
            info=self._llm(notify).prepare(name,context,choice,notify)
            self.llm_target='gpu'
            return dict(info,request_seconds=round(time.monotonic()-started,2),target=self.machine)

    def llm_chat(self,body,on_chunk):
        """Stream one chat completion from the loaded model."""
        if self.llm_target=='cpu' and self.cpu is not None:return self.cpu.llm_chat(body,on_chunk)
        stops=self.llm_stops
        with self.lock:
            # Stopped while it waited for an image or video job: never start it.
            if self.llm_stops!=stops:return {'stopped':True}
            if self.llm_backend is None or not self.llm_backend.info:
                raise ValueError('请先选择并加载语言模型。')
            return self.llm_backend.chat(body,on_chunk)

    def llm_stop(self):
        """Stop the running reply, and any that still waits for the session."""
        self.llm_stops+=1
        if self.cpu is not None:self.cpu.llm_stop()
        backend=self.llm_backend
        if backend is not None:backend.stop()

    def llm_info(self):
        if self.llm_target=='cpu' and self.cpu is not None:return self.cpu.llm_info()
        backend=self.llm_backend
        return dict(backend.info,target=self.machine) if backend is not None and backend.info else None

    # ---- Model workshop: abliteration and fine-tuning ----
    def _workshop(self,notify):
        from workshop import WorkshopSession
        for name in ('backend','video_backend','llm_backend'):
            open_backend=getattr(self,name)
            if open_backend is not None:open_backend.close();setattr(self,name,None)
        if self.workshop is None or self.workshop.session.transport is None:
            if self.workshop is not None:self.workshop.close()
            self.workshop=WorkshopSession(self._ensure_session(notify))
        return self.workshop

    def _wait_until_free(self,url):
        """The app on another device may be using the same session: do not clear its models."""
        for backend in (self.backend,self.video_backend,self.llm_backend,self.workshop):
            if backend is not None:return  # this app's own session; the caller checked its tasks
        for attempt in range(5):
            answer=requests.get(url.rstrip('/')+'/api/kernels',timeout=(10,20))
            if not answer.ok or not any(kernel.get('execution_state')=='busy' for kernel in answer.json()):return
            time.sleep(3)
        raise ValueError('你的 Kaggle 会话正在执行别的任务，可能是另一台设备在用。请等它完成，或先释放会话。')

    def _running_workshop(self):
        """The workshop of the session that is running; never asks Kaggle for a new one."""
        from workshop import SessionEnded
        if self.workshop is None or self.workshop.session.transport is None:
            url=self._read().get('jupyter_url','')
            if not url or not self._valid_connection(url):raise SessionEnded()
            if requests.get(url.rstrip('/')+'/api/kernels',timeout=(10,20)).status_code in (403,404,410):raise SessionEnded()
        return self._workshop(lambda event:None)

    def _saved_handle(self,slug):
        return self.user+'/cc-model-'+slug

    def workshop_upload(self,folder,name,store,stop,progress):
        """Put a model of this computer into the account's private storage. Needs no session."""
        from kaggle_upload import Uploader
        return Uploader(self,store,stop,progress).ensure(folder,name)

    def workshop_unupload(self,slug):
        """Delete an original model that this app uploaded."""
        if not re.fullmatch(r'cc-source-[a-z0-9-]+',slug):raise ValueError('这不是本应用上传的模型。')
        try:self._call('datasets.DatasetApiService','DeleteDataset',{'ownerSlug':self.user,'datasetSlug':slug})
        except KaggleApiError as error:
            if error.status==429:raise ValueError('Kaggle 暂时限制了请求次数，请过一分钟再试。') from None
            if error.status not in (403,404):raise

    def workshop_links(self,slug,files,stop):
        from kaggle_upload import Uploader
        return Uploader(self,'',stop,lambda event:None).links(slug,files)

    def workshop_start(self,job,config,rows,progress=None):
        with self.lock:
            self.patient=threading.get_ident()
            try:
                self._wait_until_free(self._ensure_session(progress or (lambda event:None)))
                return self._workshop(progress or (lambda event:None)).start(job,config,rows)
            finally:self.patient=None

    def workshop_call(self,function,*args):
        """poll, finish or stop the job. Never starts a new Kaggle session for it."""
        with self.lock:
            try:return self._running_workshop().call(function,*args)
            except Exception:
                # Connect again on the next call.
                if self.workshop is not None:
                    try:self.workshop.close()
                    except Exception:pass
                    self.workshop=None
                raise

    def workshop_save(self,slug,progress=None):
        with self.lock:
            return self._running_workshop().call('save',slug,self._saved_handle(slug),self.token,timeout=7200,progress=progress)

    def workshop_read(self,slug,offset,size):
        """A piece of a finished model's file, through the notebook server."""
        with self.lock:
            session=self._running_workshop()
            name=session.call('expose',slug,offset,size)
            try:
                transport=session.session.transport
                response=transport.http.get(transport.base+'/files/'+name,timeout=(20,300))
                if not response.ok or not response.content:raise RuntimeError('从 Kaggle 下载失败，请重试。')
                return response.content
            finally:session.call('unexpose')

    def _fetch_saved(self,slug,notify):
        """Bring a workshop model saved earlier into this session, if it is not there."""
        self._workshop(notify).call('fetch',slug,self._saved_handle(slug),self.token,timeout=7200,progress=notify)
        self.workshop.close();self.workshop=None

    def quota(self):
        from usage_stats import normalize_quota
        return normalize_quota(self._call('kernels.KernelsApiService','GetAcceleratorQuotaStatistics',{},timeout=(3,8)))

    def release_session(self):
        if self.cpu is not None:
            try:self.cpu.release_session()
            except Exception:pass
            self.llm_target='gpu'
        # Cancel only the exact interactive session this client connected to.
        with self.lock:
            cached=self._read();url=cached.get('jupyter_url','')
            if not url:return
            if not self._valid_connection(url):raise RuntimeError('Invalid cached session')
            match=re.fullmatch(r'/k/([0-9]+)/[^/]+/proxy/?',urlsplit(url).path)
            session_id=cached.get('kernel_session_id') or (int(match.group(1)) if match else None)
            if not isinstance(session_id,int) or session_id<=0:raise RuntimeError('Session ID unavailable')
            try:
                result=self._call('kernels.KernelsApiService','CancelKernelSession',{'kernelSessionId':session_id})
                if result.get('errorMessage') or result.get('error'):raise RuntimeError('Session cancellation failed')
            except KaggleApiError as error:
                if error.status not in (404,410):raise
            if self.backend:self.backend.close();self.backend=None
            if self.video_backend:self.video_backend.close();self.video_backend=None
            if self.llm_backend:self.llm_backend.close();self.llm_backend=None
            if self.workshop:self.workshop.close();self.workshop=None
            self._save({})

    def close(self):
        with self.lock:
            if self.backend:self.backend.close()
            if self.video_backend:self.video_backend.close()
            if self.llm_backend:self.llm_backend.close()
            if self.workshop:self.workshop.close()
            if self.cpu is not None:self.cpu.close()
            self.http.close()
