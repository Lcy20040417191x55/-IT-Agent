# 用 LangGraph 管理投影仪多轮排障，在用户确认后创建本地模拟工单。
import re
from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from ask import ask
from ingest import ROOT
from tickets import create_ticket

MODELS = sorted(p.stem for p in (ROOT / 'data').glob('*.txt'))


class State(TypedDict, total=False):
    model: str
    problem: str
    answer: str
    attempts: int
    handoff: bool
    closing: str


def collect(state):
    """允许一次说出型号和现象，也可以分两次提供。"""
    problem = interrupt('请描述投影仪故障，可以一起输入型号。')
    for model in MODELS:
        pattern = rf'(?<![a-z0-9-])(?:{re.escape(model)}|{re.escape(model.split("-", 1)[-1])})(?![a-z0-9-])'
        if re.search(pattern, problem, re.I):
            problem = re.sub(pattern, '', problem, flags=re.I).strip(' ，。:：,')
            break
    else:
        model = ''
        while model not in MODELS:
            name = interrupt('请确认设备型号：' + ' / '.join(MODELS)).upper()
            model = next((m for m in MODELS if name in (m, m.split('-', 1)[-1])), '')
    if not problem or problem in ('型号是', '型号', '投影仪'):
        problem = interrupt('具体出现了什么现象？例如：插好 HDMI 后提示无信号。')
    return {'model': model, 'problem': problem}


def diagnose(state):
    """检索只用故障描述，上轮建议单独发给模型以减少重复。"""
    answer = ask(state['problem'], state['model'], state.get('answer', ''))
    return {'answer': answer, 'attempts': state.get('attempts', 0) + 1}


def feedback(state):
    """已解决则结束，主动转人工或两轮未解决则进入工单确认。"""
    if '\n依据：' not in state['answer']:
        if state['attempts'] >= 2:
            return {'handoff': True}
        prompt = '请补充具体表现或屏幕上的提示。'
    else:
        prompt = '问题解决了吗？输入“已解决”“未解决”或补充现象。'
    text = interrupt(state['answer'] + '\n' + prompt + '也可输入“转人工”模拟报修。')
    text = text.strip(' 。！!')
    if text in ('已解决', '解决了', '好了', '可以了', '是'):
        return {'closing': '已确认解决，本次排障结束。'}
    unresolved = text in ('未解决', '没解决', '没有', '不行', '还是不行', '否')
    if unresolved and state['attempts'] < 2:
        text = interrupt('请补充已尝试的步骤或新的现象，或输入“转人工”。')
    if text == '转人工':
        return {'handoff': True}
    if state['attempts'] >= 2:
        problem = state['problem'] if unresolved else state['problem'] + '\n补充：' + text
        return {'handoff': True, 'problem': problem}
    previous = state['answer'] if '\n依据：' in state['answer'] else ''
    return {'problem': state['problem'] + '\n补充：' + text, 'answer': previous}


def ticket(state):
    """先展示工单，所有暂停点结束并确认后才调用写入工具。"""
    location = interrupt('问题尚未解决。模拟报修仅保存在本机，请输入楼栋和教室，或输入“取消”。').strip()
    cancel = {'closing': '已取消，未创建工单。'}
    if not location or location == '取消':
        return cancel
    model, problem = state['model'], state['problem']
    preview = f'地点：{location}\n型号：{model}\n故障：{problem}'
    if interrupt(preview + '\n输入“确认”保存本地模拟工单，其他输入取消。').strip() != '确认':
        return cancel
    try:
        number = create_ticket.invoke({'location': location, 'model': model, 'problem': problem})
    except OSError as error:
        return {'closing': f'工单保存失败：{error}'}
    return {'closing': f'模拟工单 {number} 已保存至 tickets/{number}.json，未发送给学校。'}


def route(state):
    """区分结束、转人工和继续排障。"""
    if state.get('closing'):
        return END
    return 'ticket' if state.get('handoff') else 'diagnose'


def build_agent():
    """将提问、排障和反馈连接成可暂停、恢复的流程。"""
    graph = StateGraph(State)
    graph.add_node('collect', collect)
    graph.add_node('diagnose', diagnose)
    graph.add_node('feedback', feedback)
    graph.add_node('ticket', ticket)
    graph.add_edge(START, 'collect')
    graph.add_edge('collect', 'diagnose')
    graph.add_edge('diagnose', 'feedback')
    graph.add_conditional_edges('feedback', route)
    graph.add_edge('ticket', END)
    return graph.compile(checkpointer=InMemorySaver())


def main():
    """每次启动只保留本次会话，退出后清空。"""
    if not MODELS:
        raise SystemExit('请先在 data/ 下准备手册并执行入库。')
    agent = build_agent()
    config = {'configurable': {'thread_id': 'cli'}}
    result = agent.invoke({}, config)
    while result.get('__interrupt__'):
        print(result['__interrupt__'][0].value)
        text = input('你（输入“退出”结束）：').strip()
        if text in ('退出', 'exit'):
            return
        if text:
            result = agent.invoke(Command(resume=text), config)
    print(result['closing'])


if __name__ == '__main__':
    try:
        main()
    except ConnectionError:
        raise SystemExit('无法连接本地 Ollama，请启动 Ollama 后重试。')
    except (EOFError, KeyboardInterrupt):
        print('\n已结束。')
