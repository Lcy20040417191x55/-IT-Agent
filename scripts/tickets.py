# 将用户确认的模拟维修工单保存为本地 JSON，不发送给学校。
import json
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from langchain_core.tools import tool

TICKET_DIR = Path(__file__).resolve().parents[1] / 'tickets'


@tool
def create_ticket(location: str, model: str, problem: str) -> str:
    """保存一张本地模拟维修工单并返回编号。"""
    ticket_id = 'IT-' + uuid4().hex[:12].upper()
    ticket = {
        'id': ticket_id,
        'created_at': datetime.now().astimezone().isoformat(timespec='seconds'),
        'status': '待处理（模拟）',
        'location': location,
        'model': model,
        'problem': problem,
    }
    TICKET_DIR.mkdir(exist_ok=True)
    with (TICKET_DIR / f'{ticket_id}.json').open('x', encoding='utf-8') as file:
        json.dump(ticket, file, ensure_ascii=False, indent=2)
    return ticket_id
