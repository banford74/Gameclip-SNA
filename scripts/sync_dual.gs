/**
 * Gameclip-SNA 同步端点（主看板 + 二轮评测，合一份代码）
 *
 * 为什么合成一份：同一个 Apps Script 项目只有一套 Script Properties（SHEET_ID），
 * 所以「同一项目的第二个部署」仍然写进同一本表格。与其新建项目重新授权，
 * 不如让同一份代码按 payload 自动分流：
 *   - 主看板 payload 没有 round 字段  → 写 'labels' 表，10 列（老格式，完全不变）
 *   - 评测页 payload 带 round（如 r2）→ 写 'labels_r2' 表，14 列（新格式）
 *
 * 部署：部署 → 管理部署 → 对**每个**部署点铅笔 → 版本选「最新」→ 部署。
 *        两个 URL 都跑这份代码，主看板 URL 不用变。
 * 列：labels_r2 = round, annotator, clip_id, stance, intensity, mixed_type,
 *                 p_codes, r_codes, evidence, confidence, trace_points,
 *                 irony_guess, notes, annotated_at
 *     labels    = annotator, clip_id, stance, intensity, p_codes, r_codes,
 *                 evidence, confidence, notes, annotated_at
 */

var HEAD_MAIN = ['annotator', 'clip_id', 'stance', 'intensity', 'p_codes', 'r_codes',
                 'evidence', 'confidence', 'notes', 'annotated_at'];
var HEAD_EVAL = ['round', 'annotator', 'clip_id', 'stance', 'intensity', 'mixed_type',
                 'p_codes', 'r_codes', 'evidence', 'confidence', 'trace_points',
                 'irony_guess', 'notes', 'annotated_at'];

function ss_() {
  var props = PropertiesService.getScriptProperties();
  var id = props.getProperty('SHEET_ID');
  var ss = null;
  if (id) { try { ss = SpreadsheetApp.openById(id); } catch (e) { ss = null; } }
  if (!ss) { ss = SpreadsheetApp.create('Gameclip labels'); props.setProperty('SHEET_ID', ss.getId()); }
  return ss;
}

function sheet_(ss, name, head) {
  var sh = ss.getSheetByName(name);
  if (!sh) sh = ss.insertSheet(name);
  if (sh.getLastRow() === 0) sh.appendRow(head);
  return sh;
}

function csvOut_(sh) {
  var values = sh.getDataRange().getValues();
  var lines = values.map(function (row) {
    return row.map(function (v) {
      v = String(v == null ? '' : v);
      return /[",\n]/.test(v) ? '"' + v.replace(/"/g, '""') + '"' : v;
    }).join(',');
  });
  return ContentService.createTextOutput(lines.join('\n')).setMimeType(ContentService.MimeType.CSV);
}

function jsonOut_(obj) {
  return ContentService.createTextOutput(JSON.stringify(obj)).setMimeType(ContentService.MimeType.JSON);
}

function doGet(e) {
  var p = (e && e.parameter) || {};
  var ss = ss_();
  var isEval = String(p.round || p.tab || '').toLowerCase().indexOf('r2') >= 0;
  if (String(p.format || '').toLowerCase() === 'csv') {
    return csvOut_(isEval ? sheet_(ss, 'labels_r2', HEAD_EVAL) : sheet_(ss, 'labels', HEAD_MAIN));
  }
  var sh = isEval ? sheet_(ss, 'labels_r2', HEAD_EVAL) : sheet_(ss, 'labels', HEAD_MAIN);
  return jsonOut_({
    ok: true,
    message: 'gameclip sync endpoint is up (main + eval)',
    tab: isEval ? 'labels_r2' : 'labels',
    spreadsheetUrl: ss.getUrl(),
    rows: Math.max(0, sh.getLastRow() - 1),
    csvUrl: ScriptApp.getService().getUrl() + (isEval ? '?format=csv&round=r2' : '?format=csv')
  });
}

function doPost(e) {
  var body = {};
  try { body = JSON.parse(e.postData.contents); }
  catch (err) { return jsonOut_({ ok: false, error: 'bad json' }); }

  var ss = ss_();
  var isEval = body.round != null && String(body.round) !== '';
  var head = isEval ? HEAD_EVAL : HEAD_MAIN;
  var keys = isEval ? 3 : 2;
  var sh = sheet_(ss, isEval ? 'labels_r2' : 'labels', head);

  var last = sh.getLastRow();
  var existing = {};
  if (last > 1) {
    var data = sh.getRange(2, 1, last - 1, keys).getValues();
    for (var i = 0; i < data.length; i++) {
      var k = [];
      for (var j = 0; j < keys; j++) k.push(String(data[i][j]));
      existing[k.join('|')] = i + 2;
    }
  }

  var annotator = String(body.annotator);
  var round = isEval ? String(body.round) : '';
  var labels = body.labels || {};
  var updates = [], appends = [];
  for (var cid in labels) {
    var r = labels[cid] || {};
    if (!r.stance) continue;
    var key, row;
    if (isEval) {
      key = round + '|' + annotator + '|' + cid;
      row = [round, annotator, cid, r.stance || '', r.intensity || '', r.mixed_type || '',
             r.p_codes || '', r.r_codes || '', r.evidence || '', r.confidence || '',
             r.trace_points || '', r.irony_guess || '', r.notes || '', r.annotated_at || ''];
    } else {
      key = annotator + '|' + cid;
      row = [annotator, cid, r.stance || '', r.intensity || '', r.p_codes || '',
             r.r_codes || '', r.evidence || '', r.confidence || '', r.notes || '',
             r.annotated_at || ''];
    }
    if (existing[key]) updates.push({ row: existing[key], vals: row });
    else appends.push(row);
  }
  updates.forEach(function (u) { sh.getRange(u.row, 1, 1, head.length).setValues([u.vals]); });
  if (appends.length) {
    sh.getRange(sh.getLastRow() + 1, 1, appends.length, head.length).setValues(appends);
  }

  return jsonOut_({
    ok: true, tab: isEval ? 'labels_r2' : 'labels', round: round,
    updated: updates.length, appended: appends.length, spreadsheetUrl: ss.getUrl()
  });
}

/**
 * 维护：清掉主表 labels 里因代码切换写错列的行（A 列不是标注员编号 / 是 r2 开头）。
 * 用法：编辑器里选中这个函数 → 点「运行」。只删不搬，删前会打印行号。
 */
function cleanupLabels() {
  var ss = ss_();
  var sh = ss.getSheetByName('labels');
  if (!sh) return '没有 labels 表';
  var last = sh.getLastRow();
  if (last < 2) return '空表';
  var colA = sh.getRange(2, 1, last - 1, 1).getValues();
  var bad = [];
  for (var i = 0; i < colA.length; i++) {
    var v = String(colA[i][0]).trim();
    if (!(v === '1' || v === '2' || v === '3' || v === '4')) bad.push(i + 2);
  }
  for (var j = bad.length - 1; j >= 0; j--) sh.deleteRow(bad[j]);
  return '删除 ' + bad.length + ' 行：' + bad.join(',');
}
