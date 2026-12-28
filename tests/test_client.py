"""SDK behavior tests against a mock transport: no network, no spend."""

import json

import httpx
import pytest

import corent.client as client_mod
from corent import Corent, InsufficientBalanceError
from corent.errors import GenerationFailedError


def make_client(handler) -> Corent:
    c = Corent("co_live_test", base_url="https://api.test")
    c._http = httpx.Client(
        base_url="https://api.test",
        transport=httpx.MockTransport(handler),
        headers={"Authorization": "Bearer co_live_test"},
    )
    return c


def test_image_generate_submits_async_and_polls(monkeypatch):
    monkeypatch.setattr(client_mod, "POLL_INTERVAL_S", 0)
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        if request.url.path == "/v1/images/generate":
            body = json.loads(request.content)
            assert body["async"] is True  # timeout-safety by default
            assert request.headers.get("Idempotency-Key")  # auto retry-safety
            return httpx.Response(202, json={"id": "j1", "status": "processing"})
        if len(calls) < 3:
            return httpx.Response(200, json={"id": "j1", "status": "processing"})
        return httpx.Response(200, json={
            "id": "j1", "status": "completed",
            "images": [{"url": "https://cdn/x.jpg", "width": 608, "height": 1088}],
            "meta": {"model": "image-routed", "cost_cents": 2},
        })

    image = make_client(handler).images.generate("a lighthouse", aspect_ratio="9:16")
    assert (image.width, image.height, image.cost_cents) == (608, 1088, 2)
    assert calls[0] == ("POST", "/v1/images/generate")


def test_pinned_model_goes_out_verbatim_and_comes_back_branded(monkeypatch):
    monkeypatch.setattr(client_mod, "POLL_INTERVAL_S", 0)
    sent = []

    def handler(request):
        if request.url.path == "/v1/images/generate":
            body = json.loads(request.content)
            sent.append(body["model"])
            assert "tier" not in body and "quality" not in body  # a pin needs neither
            return httpx.Response(202, json={"id": "j4", "status": "processing"})
        return httpx.Response(200, json={
            "id": "j4", "status": "completed",
            "images": [{"url": "https://cdn/y.jpg", "width": 1024, "height": 1024}],
            "meta": {"model": "corent-flux-schnell", "cost_cents": 1},
        })

    client = make_client(handler)
    image = client.images.generate("a lighthouse", model="corent-flux-schnell")
    client.images.generate("a lighthouse", model="flux-schnell")  # older spelling
    # The SDK is a pipe, not a translator: it forwards both spellings unchanged
    # and reports back whatever the API published.
    assert sent == ["corent-flux-schnell", "flux-schnell"]
    assert image.model == "corent-flux-schnell"


def test_failed_job_raises_and_names_the_error(monkeypatch):
    monkeypatch.setattr(client_mod, "POLL_INTERVAL_S", 0)

    def handler(request):
        if request.url.path == "/v1/images/generate":
            return httpx.Response(202, json={"id": "j2", "status": "processing"})
        return httpx.Response(200, json={"id": "j2", "status": "failed", "error": "all_providers_failed"})

    with pytest.raises(GenerationFailedError, match="all_providers_failed"):
        make_client(handler).images.generate("x")


def test_402_maps_to_insufficient_balance():
    def handler(request):
        return httpx.Response(402, json={"detail": "Insufficient balance"})

    with pytest.raises(InsufficientBalanceError):
        make_client(handler).images.generate("x")


def test_429_retries_then_succeeds(monkeypatch):
    monkeypatch.setattr(client_mod.time, "sleep", lambda s: None)
    attempts = []

    def handler(request):
        attempts.append(1)
        if len(attempts) == 1:
            return httpx.Response(429, headers={"Retry-After": "0"})
        return httpx.Response(200, json={"balance_cents": 845})

    assert make_client(handler).balance_cents() == 845
    assert len(attempts) == 2


def test_wait_false_returns_job_handle():
    def handler(request):
        return httpx.Response(202, json={"id": "j3", "status": "processing"})

    job = make_client(handler).images.generate("x", wait=False)
    assert job.id == "j3"
    assert job.status == "processing"


def test_open_catalogue_preserves_filters_and_readiness():
    def handler(request):
        assert request.method == 'GET'
        assert request.url.path == '/v1/open/models'
        assert request.url.params['query'] == 'Qwen & vision'
        assert request.url.params['offset'] == '100'
        return httpx.Response(200, json={'models': [{'cloud_available': False}], 'next_offset': None})
    result = make_client(handler).open_models(query='Qwen & vision', offset=100)
    assert result['models'][0]['cloud_available'] is False


def test_open_execution_uses_same_key_and_budget_contract():
    calls=[]
    def handler(request):
        calls.append(request)
        return httpx.Response(200,json={'id':'00000000-0000-0000-0000-000000000001','state':'uncertain'})
    c=make_client(handler)
    result=c.open_run('corent/open/test','hello',max_cost_cents=10,idempotency_key='stable')
    assert calls[0].headers['Idempotency-Key']=='stable'
    assert json.loads(calls[0].content)=={'model':'corent/open/test','input':{'prompt':'hello','max_new_tokens':128},'max_cost_cents':10}
    c.open_run_status(result['id']); c.open_run_reconcile(result['id']); c.open_run_stop(result['id'])
    assert [r.url.path.rsplit('/',1)[-1] for r in calls]==['runs',result['id'],'reconcile','stop']


def test_open_execution_never_retries_uncertain_transport():
    calls=[]
    def handler(request):
        calls.append(request)
        raise httpx.ReadTimeout('uncertain')
    with pytest.raises(Exception):
        make_client(handler).open_run('corent/open/test','hello',max_cost_cents=10,idempotency_key='stable')
    assert len(calls)==1


def test_compute_connection_uses_management_route_and_keeps_upstream_key_in_body():
    calls=[]
    def handler(request):
        calls.append(request)
        return httpx.Response(201,json={'model':'corent-private-mine','verification':'not_tested'})
    result=make_client(handler).connect_compute(name='mine',base_url='https://gpu.example/v1',model_id='weights',api_key='server-secret',display_name='Mine')
    assert result['model']=='corent-private-mine'
    assert calls[0].url.path=='/v1/compute/endpoints'
    assert 'server-secret' not in str(calls[0].url)
    assert json.loads(calls[0].content)['api_key']=='server-secret'


@pytest.mark.parametrize('method,args',[('upscale',['https://image.test/x.png']),('remove_background',['https://image.test/x.png']),('edit',['https://image.test/x.png','https://image.test/mask.png','Blue'])])
def test_image_tools_forward_spending_ceiling(method,args):
    calls=[]
    def handler(request):
        calls.append(json.loads(request.content))
        return httpx.Response(200,json={'id':'job','image_url':'https://image.test/result.png','meta':{'cost_cents':2}})
    getattr(make_client(handler).images,method)(*args,max_cost_cents=3)
    assert calls[0]['max_cost_cents']==3


def test_workspace_memory_contract_and_version_guard():
    sent=[]
    def handler(request):
        sent.append(request)
        return httpx.Response(200,json={'version':2,'value':{'note':'hello'}})
    c=make_client(handler)
    c.workspace();c.memory_list(namespace='project');c.memory_get('notes',namespace='project')
    c.memory_put('notes',{'note':'hello'},namespace='project',expected_version=1)
    c.memory_delete('notes',namespace='project',expected_version=2)
    assert sent[0].url.path=='/v1/workspace'
    assert sent[1].url.params['namespace']=='project'
    assert json.loads(sent[3].content)=={'value':{'note':'hello'},'expected_version':1}
    assert sent[4].method=='DELETE' and sent[4].url.params['expected_version']=='2'
    with pytest.raises(ValueError):c.memory_get('../other')


def test_open_generate_preserves_media_input_and_never_retries_transport():
    seen=[]
    def handler(request):
        seen.append(request)
        assert request.url.path == '/v1/open/runs'
        assert json.loads(request.content)['input'] == {'prompt':'A cup','width':512,'steps':8}
        assert request.headers['Idempotency-Key']=='stable-media'
        raise httpx.ReadTimeout('lost reply')
    with pytest.raises(Exception):
        make_client(handler).open_generate('corent/open/image',{'prompt':'A cup','width':512,'steps':8},max_cost_cents=20,idempotency_key='stable-media')
    assert len(seen)==1


def test_activation_preserves_stable_key_without_customer_run():
    sent=[]
    def handler(r):
        sent.append(r)
        return httpx.Response(200,json={'id':'00000000-0000-0000-0000-000000000001','state':'queued'})
    c=make_client(handler)
    c.open_activation_options(offset=100)
    result=c.open_activate('corent/open/new',idempotency_key='stable-activation')
    c.open_activation_status(result['id'])
    assert sent[0].url.params['offset']=='100'
    assert sent[1].headers['Idempotency-Key']=='stable-activation'
    assert json.loads(sent[1].content)=={'model':'corent/open/new'}
    assert sent[2].url.path.endswith(result['id'])


def test_invocation_preserves_parent_and_budget_without_retry_or_memory():
    seen=[]
    invocation='00000000-0000-4000-8000-000000000001'
    def handler(r):
        seen.append(r)
        return httpx.Response(202 if len(seen)==1 else 200,json={'id':invocation,'state':'preparing'})
    c=make_client(handler)
    c.open_invoke('corent/open/new',{'prompt':'Hello'},max_cost_cents=17,idempotency_key='one-job',expires_in_seconds=600)
    c.open_invocation_status(invocation);c.open_invocation_reconcile(invocation);c.open_invocation_stop(invocation)
    assert json.loads(seen[0].content)=={'model':'corent/open/new','input':{'prompt':'Hello'},'max_cost_cents':17,'expires_in_seconds':600}
    assert seen[0].headers['Idempotency-Key']=='one-job'
    assert [(r.method,r.url.path) for r in seen]==[
        ('POST','/v1/open/invocations'),('GET','/v1/open/invocations/'+invocation),
        ('POST','/v1/open/invocations/'+invocation+'/reconcile'),('POST','/v1/open/invocations/'+invocation+'/stop')]
    attempts=[]
    def lost(r): attempts.append(r);raise httpx.ReadTimeout('uncertain')
    with pytest.raises(Exception):make_client(lost).open_invoke('m',{'prompt':'Hello'},max_cost_cents=1,idempotency_key='same')
    assert len(attempts)==1
