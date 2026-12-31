"""Compose the reused offline XLeO viewer. Only the explicitly private report embeds original files."""
import ast,base64,html,json
from pathlib import Path
from xml.etree import ElementTree as ET
HERE=Path(__file__).resolve().parent

def originals(xml_path):
    root=xml_path.parent.resolve();names={'xleo.xml','xleo.urdf'};names.update(m.attrib['file'] for m in ET.parse(xml_path).findall('asset/mesh'));out={}
    for name in sorted(names):
        path=(root/name).resolve()
        if not path.is_relative_to(root) or not path.is_file():raise ValueError('Missing model asset: '+name)
        out[name]=base64.b64encode(path.read_bytes()).decode('ascii')
    return out

def code_block(file,symbol):
    text=(HERE/file).read_text();node=next(n for n in ast.walk(ast.parse(text)) if isinstance(n,ast.FunctionDef) and n.name==symbol)
    return '<pre style="overflow:auto;padding:1em;background:#eef4f4"><code>'+html.escape(ast.get_source_segment(text,node))+'</code></pre>'

def section(*,private_xml=None):
    data=originals(private_xml) if private_xml is not None else None
    policy=('本地完整版：正文内嵌整机 MJCF、URDF 和全部原始 STL，无需联网。' if data is not None else '公开版不分发整机 XML、URDF 或 STL。选择你获授权使用的 xleo 模型目录（含 xleo.xml 与 meshes/），即可在本节查看完整整机。文件只在本浏览器读取。')
    return '''<section id="xleo-model"><h2 id="xleo-title">小六 XLeO · 完整机器人模型（Sprint 05 复用）</h2><p>'''+policy+'''</p><div style="display:flex;flex-wrap:wrap;align-items:center;gap:.7em"><label>加载本地模型目录 <input id="xm-files" type="file" webkitdirectory multiple></label><button type="button" id="xm-reset">恢复初始位姿和视角</button><label><input type="checkbox" id="xm-col"> 查看碰撞几何</label></div><p id="xm-status" role="status">初始化离线查看器…</p><canvas id="xm-canvas" width="900" height="520" tabindex="0" aria-label="可交互的小六整机三维模型" style="display:none;width:100%;height:clamp(320px,55vh,610px);touch-action:none;background:#eaf1f2;border-radius:8px"></canvas><div id="xm-tools" hidden><label>关节 <select id="xm-joint"></select></label> <input id="xm-angle" type="range" step="0.001"> <output id="xm-value"></output><p><small>拖动旋转，滚轮缩放。滑块仅展示 MJCF 运动学，不是接触回放或硬件控制。</small></p><details><summary>整机描述文件（原文）</summary><label>选择 <select id="xm-source"></select></label><pre id="xm-xml" style="max-height:24em;overflow:auto;background:#eef4f4"></pre></details></div>'''+('<script type="application/json" id="xm-private">'+json.dumps(data,separators=(',',':'))+'</script>' if data is not None else '')+'<script>'+(HERE/'model_viewer.js').read_text()+'</script><h3>本轮实际执行的小六代码</h3><p>无标签测量：只读取已执行的关节位形、命令和二值触发区间，不读取 GT 皮肤点；同时给出中心行程与保守包络。</p>'+code_block('measure05.py','estimate')+'<p>工作空间布置在执行前冻结并校验；任务区域限于预定义的单侧小腿拓扑。</p>'+code_block('robot05.py','freeze')+'<p>现有 RRTConnect 适配层使用真实人体与指尖连续保护的边回调；本轮没有把夹具回调当作人体安全证明。</p>'+code_block('ompl05.py','transit')+'<p>完整实现：<a href="scripts/measure05.py">测量</a> · <a href="scripts/robot05.py">场景与执行</a> · <a href="scripts/ompl05.py">规划器适配</a> · <a href="scripts/ideal05.py">冻结推理</a>。</p></section>'
