"""Compose an offline XLeO viewer. Only the explicitly private report may embed original files."""
import ast
import base64
import html
import json
from pathlib import Path
from xml.etree import ElementTree as ET

HERE = Path(__file__).resolve().parent


def originals(xml_path):
    root = xml_path.parent.resolve()
    names = {'xleo.xml', 'xleo.urdf'}
    names.update(m.attrib['file'] for m in ET.parse(xml_path).findall('asset/mesh'))
    data = {}
    for name in sorted(names):
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError('Missing model asset: ' + name)
        data[name] = base64.b64encode(path.read_bytes()).decode('ascii')
    return data


def code_block(file, symbol):
    text = (HERE / file).read_text()
    nodes = ast.walk(ast.parse(text))
    node = next(n for n in nodes if isinstance(n, ast.FunctionDef) and n.name == symbol)
    return '<pre style="overflow:auto;padding:1em;background:#eef4f4"><code>' + html.escape(ast.get_source_segment(text, node)) + '</code></pre>'


def section(*, private_xml=None):
    data = originals(private_xml) if private_xml is not None else None
    policy = ('本地完整版：正文内嵌整机 MJCF、URDF 和全部原始 STL，无需联网。' if data is not None else '公开版不分发整机 XML、URDF 或 STL。选择你获授权使用的 xleo 模型目录（含 xleo.xml 与 meshes/），即可在本节查看完整整机。文件只在本浏览器读取。')
    return '''<section id="xleo-model" aria-labelledby="xleo-title"><h2 id="xleo-title">小六 XLeO · 完整机器人模型</h2><p>''' + policy + '''</p><div style="display:flex;flex-wrap:wrap;align-items:center;gap:.7em"><label>加载本地模型目录 <input id="xm-files" type="file" webkitdirectory multiple></label><button type="button" id="xm-reset">恢复初始位姿和视角</button><label><input type="checkbox" id="xm-col"> 查看碰撞几何</label></div><p id="xm-status" role="status">初始化离线查看器…</p><canvas id="xm-canvas" width="900" height="520" tabindex="0" aria-label="可交互的小六整机三维模型，拖动或用方向键旋转，滚轮或加减键缩放" style="display:none;width:100%;height:clamp(320px,55vh,610px);touch-action:none;background:#eaf1f2;border-radius:8px"></canvas><div id="xm-tools" hidden><label>关节 <select id="xm-joint"></select></label> <input id="xm-angle" type="range" step="0.001" aria-label="关节角（弧度）"> <output id="xm-value"></output><p><small>拖动旋转，滚轮缩放。滑块仅展示 MJCF 运动学，不是接触回放或硬件控制；下文的命中结论来自原实验。</small></p><details><summary>整机描述文件（原文）</summary><label>选择 <select id="xm-source"></select></label><pre id="xm-xml" style="max-height:24em;overflow:auto;background:#eef4f4"></pre></details></div><noscript>三维模型查看器需要浏览器启用 JavaScript。</noscript>''' + ('<script type="application/json" id="xm-private">' + json.dumps(data,separators=(',',':')) + '</script>' if data is not None else '') + '<script>' + (HERE/'model_viewer.js').read_text() + '</script><h3>本轮实际运行的小六代码</h3><p>夹具位置逆解：由 MuJoCo 前向运动学求当前探头位置，计算右臂雅可比并把更新限制在关节范围内。终点求解本身不证明路径安全。</p>' + code_block('fixed04.py','posik') + '<p>以下是本轮逐段调用的碰撞检查入口：若中间位姿及运动界不足以证明整段安全，则细分；到达深度上限仍不确定就停止。</p>' + code_block('fixed04.py','certify') + '<p>完整实现：<a href="scripts/fixed04.py">夹具、IK 与保护</a> · <a href="scripts/contact04.py">有限胶囊首次接触</a> · <a href="scripts/human04.py">人体 Oracle</a> · <a href="scripts/planner04.py">OMPL 规划与复核</a>。</p></section>'
