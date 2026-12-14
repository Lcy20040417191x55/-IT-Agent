# 模拟模型回复，运行真实 LangGraph 对话流程和临时目录中的工单工具。
import json
from unittest.mock import Mock

import pytest
from langgraph.types import Command

import agent
import tickets


@pytest.fixture
def chat(monkeypatch, tmp_path):
    """每个测试单独启动会话，工单只写到测试目录。"""
    monkeypatch.setattr(tickets, 'TICKET_DIR', tmp_path / 'tickets')
    monkeypatch.setattr(agent, 'MODELS', ['BENQ-MX560', 'EPSON-CB-X49'])
    monkeypatch.setattr(agent, 'ask', Mock(return_value='检查线缆。\n依据：手册第 46 页。'))
    graph = agent.build_agent()
    config = {'configurable': {'thread_id': 'test'}}
    graph.invoke({}, config)

    def send(*messages):
        """按顺序恢复暂停的节点，返回最后一次回复。"""
        for text in messages:
            result = graph.invoke(Command(resume=text), config)
        return result

    return send


def test_collect_model_then_solve(chat):
    result = chat('没有画面', '未知型号')
    assert '型号' in result['__interrupt__'][0].value
    agent.ask.assert_not_called()
    result = chat('mx560', '已解决')
    agent.ask.assert_called_once_with('没有画面', 'BENQ-MX560', '')
    assert '已确认解决' in result['closing']
    assert not tickets.TICKET_DIR.exists()


def test_follow_up_keeps_context(chat):
    result = chat('CB-X49', '没有画面', '未解决', '已经换线', '好了')
    assert result['attempts'] == 2
    assert agent.ask.call_count == 2
    agent.ask.assert_called_with('没有画面\n补充：已经换线', 'EPSON-CB-X49', agent.ask.return_value)
    assert '已确认解决' in result['closing']


def test_no_evidence_requests_detail_then_handoff(chat):
    agent.ask.return_value = '没有足够资料'
    result = chat('MX560异常')
    assert '补充' in result['__interrupt__'][0].value
    result = chat('显示错误代码')
    assert '教室' in result['__interrupt__'][0].value
    assert not tickets.TICKET_DIR.exists()


@pytest.mark.parametrize('messages', [('取消',), ('A302', '否'), ('A302', '不确认')])
def test_cancel_never_writes_ticket(chat, messages):
    result = chat('MX560无信号', '转人工', *messages)
    assert '取消' in result['closing']
    assert not tickets.TICKET_DIR.exists()


def test_handoff_requires_confirmation(chat):
    """两轮未解决时，只有确认后才创建一张包含完整描述的工单。"""
    result = chat('MX560无信号', '未解决', '已经换线', '仍然黑屏', '教学楼A302')
    preview = result['__interrupt__'][0].value
    assert all(item in preview for item in ('教学楼A302', 'BENQ-MX560', '已经换线', '仍然黑屏'))
    assert not tickets.TICKET_DIR.exists()

    result = chat('确认')
    path, = tickets.TICKET_DIR.glob('*.json')
    ticket = json.loads(path.read_text(encoding='utf-8'))
    assert ticket['id'] == path.stem and ticket['id'] in result['closing']
    assert ticket['model'] == 'BENQ-MX560'
    assert ticket['location'] == '教学楼A302'
    assert ticket['problem'] == '无信号\n补充：已经换线\n补充：仍然黑屏'
    assert ticket['status'] == '待处理（模拟）'


def test_ticket_write_failure(chat):
    # 用同名文件阻止创建目录，模拟无法保存工单。
    tickets.TICKET_DIR.touch()
    result = chat('MX560无信号', '转人工', 'A302', '确认')
    assert '保存失败' in result['closing']
