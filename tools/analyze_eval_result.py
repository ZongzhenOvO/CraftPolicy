#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""Summarize a merged Bench2Drive/RIFT evaluation result.

Recomputes the global statistics and the Multi-Ability metric from
``simulation_results.json`` (the per-route records) so that ability counts are
available in addition to the rates already stored in ``metrics``.

Writes ``report.md``, ``report.html`` and a few CSV tables into ``--out``.

Usage:
    python tools/analyze_eval_result.py \
        --result log/eval/<exp>/<run>/simulation_results.json \
        --out    log/eval/<exp>/<run>/report
"""
import argparse
import collections
import html
import json
import os
from datetime import datetime

# Mirrors rift/scenario/statistics_manager.py; imported when the runtime env
# provides the package dependencies, otherwise the copy below is used.
try:  # pragma: no cover - depends on the local environment
    from rift.scenario.statistics_manager import ABILITY_MAP, TRAFFIC_SIGNS_SCENARIOS
except Exception:  # noqa: BLE001
    ABILITY_MAP = {
        "Overtaking": [
            'Accident', 'AccidentTwoWays', 'ConstructionObstacle', 'ConstructionObstacleTwoWays',
            'HazardAtSideLaneTwoWays', 'HazardAtSideLane', 'ParkedObstacleTwoWays', 'ParkedObstacle',
            'VehicleOpensDoorTwoWays',
        ],
        "Merging": [
            'CrossingBicycleFlow', 'EnterActorFlow', 'HighwayExit', 'InterurbanActorFlow',
            'HighwayCutIn', 'InterurbanAdvancedActorFlow', 'MergerIntoSlowTrafficV2',
            'MergerIntoSlowTraffic', 'NonSignalizedJunctionLeftTurn', 'NonSignalizedJunctionRightTurn',
            'NonSignalizedJunctionLeftTurnEnterFlow', 'ParkingExit', 'SequentialLaneChange',
            'SignalizedJunctionLeftTurn', 'SignalizedJunctionRightTurn',
            'SignalizedJunctionLeftTurnEnterFlow',
        ],
        "Emergency_Brake": [
            'BlockedIntersection', 'DynamicObjectCrossing', 'HardBreakRoute', 'OppositeVehicleTakingPriority',
            'OppositeVehicleRunningRedLight', 'ParkingCutIn', 'PedestrianCrossing',
            'ParkingCrossingPedestrian', 'StaticCutIn', 'VehicleTurningRoute', 'VehicleTurningRoutePedestrian',
            'ControlLoss',
        ],
        "Give_Way": ['InvadingTurn', 'YieldToEmergencyVehicle'],
        "Traffic_Sign": [
            'BlockedIntersection', 'OppositeVehicleTakingPriority', 'OppositeVehicleRunningRedLight',
            'PedestrianCrossing', 'VehicleTurningRoute', 'VehicleTurningRoutePedestrian', 'EnterActorFlow',
            'CrossingBicycleFlow', 'NonSignalizedJunctionLeftTurn', 'NonSignalizedJunctionRightTurn',
            'NonSignalizedJunctionLeftTurnEnterFlow', 'SignalizedJunctionLeftTurn', 'SignalizedJunctionRightTurn',
            'SignalizedJunctionLeftTurnEnterFlow', 'T_Junction', 'VanillaNonSignalizedTurn',
            'VanillaSignalizedTurnEncounterGreenLight', 'VanillaSignalizedTurnEncounterRedLight',
            'VanillaNonSignalizedTurnEncounterStopsign',
        ],
    }
    TRAFFIC_SIGNS_SCENARIOS = set(ABILITY_MAP["Traffic_Sign"])

INFRACTION_LABELS = {
    'collisions_layout': '碰撞-静态物',
    'collisions_pedestrian': '碰撞-行人',
    'collisions_vehicle': '碰撞-车辆',
    'red_light': '闯红灯',
    'stop_infraction': '闯停车标志',
    'outside_route_lanes': '驶出车道（车道外距离）',
    'yield_emergency_vehicle_infractions': '未避让紧急车辆',
    'scenario_timeouts': '场景超时',
    'route_dev': '路线偏离',
    'vehicle_blocked': '车辆被堵',
    'route_timeout': '路线超时',
}
INFRACTION_ORDER = list(INFRACTION_LABELS)


def clean_success(record):
    """Same criterion used by StatisticsManager.compute_global_statistics."""
    return record['status'] in ('Completed', 'Perfect') and all(
        len(v) == 0 for v in record['infractions'].values()
    )


def ability_success(record):
    """Clean success plus the extra junction-completion rule for traffic signs."""
    ok = clean_success(record)
    if record['scenario_name'] in TRAFFIC_SIGNS_SCENARIOS:
        junction_completion = record['meta'].get('junction_completion')
        if junction_completion is None:
            return False
        return (
            ok
            and record['scores']['score_route'] / 100.0 > junction_completion
            and not record['infractions'].get('stop_infraction')
            and not record['infractions'].get('red_light')
        )
    return ok


def fmt(value, digits=1):
    if value is None:
        return '-'
    return f'{value:.{digits}f}'


def pct(value, digits=1):
    return f'{value * 100:.{digits}f}%'


def collect(records):
    n = len(records)
    total = max(n, 1)

    status_counts = collections.Counter(r['status'] for r in records)
    perfect = status_counts.get('Perfect', 0)
    completed = status_counts.get('Completed', 0)
    failed = n - perfect - completed

    score_sum = sum(r['scores']['score_composed'] for r in records)
    route_sum = sum(r['scores']['score_route'] for r in records)
    penalty_sum = sum(r['scores']['score_penalty'] for r in records)

    raw_inf = collections.Counter()
    for r in records:
        for key, items in r['infractions'].items():
            raw_inf[key] += len(items)

    # Per-km rates follow StatisticsManager exactly: the denominator is the
    # route length weighted by route completion, and outside_route_lanes is a
    # percentage value parsed from the infraction message rather than a count.
    km_driven = sum(
        r['meta']['route_length'] / 1000 * r['scores']['score_route'] / 100
        for r in records
    )
    km_driven = max(km_driven, 0.001)
    inf_per_km = {}
    for key in INFRACTION_ORDER:
        if key == 'outside_route_lanes':
            acc = 0.0
            for r in records:
                items = r['infractions'].get(key) or []
                if items:
                    acc += float(items[0].split(' ')[8]) / 1000
            # official code keeps this as the summed off-lane distance in km
            inf_per_km[key] = acc
        else:
            inf_per_km[key] = raw_inf.get(key, 0) / km_driven

    length_km = sum(r['meta']['route_length'] for r in records) / 1000.0
    game_h = sum(r['meta']['duration_game'] for r in records) / 3600.0
    system_h = sum(r['meta']['duration_system'] for r in records) / 3600.0

    # Multi-Ability
    ability_rows = []
    for ability, scenario_types in ABILITY_MAP.items():
        subset = [r for r in records if r['scenario_name'] in scenario_types]
        succ = [r for r in subset if ability_success(r)]
        rate = len(succ) / len(subset) if subset else 0.0
        ability_rows.append({
            'ability': ability,
            'n': len(subset),
            'success': len(succ),
            'rate': rate,
            'avg_ds': (sum(r['scores']['score_composed'] for r in subset) / len(subset)) if subset else 0.0,
            'avg_rc': (sum(r['scores']['score_route'] for r in subset) / len(subset)) if subset else 0.0,
        })
    multi_ability = sum(a['rate'] for a in ability_rows) / len(ability_rows) if ability_rows else 0.0

    # scenario type table
    by_scenario = collections.defaultdict(list)
    for r in records:
        by_scenario[r['scenario_name']].append(r)
    scenario_rows = []
    for name, subset in by_scenario.items():
        succ = sum(1 for r in subset if clean_success(r))
        scenario_rows.append({
            'scenario': name,
            'n': len(subset),
            'success': succ,
            'rate': succ / len(subset),
            'avg_ds': sum(r['scores']['score_composed'] for r in subset) / len(subset),
            'avg_rc': sum(r['scores']['score_route'] for r in subset) / len(subset),
        })
    scenario_rows.sort(key=lambda x: (-x['n'], -x['rate'], x['scenario']))

    # town / weather
    by_town = collections.defaultdict(list)
    by_weather = collections.defaultdict(list)
    for r in records:
        by_town[r['town_name']].append(r)
        by_weather[str(r['weather_id'])].append(r)
    town_rows = [{
        'town': town,
        'n': len(subset),
        'success': sum(1 for r in subset if clean_success(r)),
        'rate': sum(1 for r in subset if clean_success(r)) / len(subset),
        'avg_ds': sum(r['scores']['score_composed'] for r in subset) / len(subset),
        'avg_rc': sum(r['scores']['score_route'] for r in subset) / len(subset),
    } for town, subset in by_town.items()]
    town_rows.sort(key=lambda x: -x['n'])

    weather_rows = [{
        'weather': w,
        'n': len(subset),
        'success': sum(1 for r in subset if clean_success(r)),
        'rate': sum(1 for r in subset if clean_success(r)) / len(subset),
        'avg_ds': sum(r['scores']['score_composed'] for r in subset) / len(subset),
    } for w, subset in by_weather.items()]
    weather_rows.sort(key=lambda x: x['weather'])

    # histogram of driving scores
    buckets = [(0, 20), (20, 40), (40, 60), (60, 80), (80, 100.0001)]
    histogram = []
    for lo, hi in buckets:
        cnt = sum(1 for r in records if lo <= r['scores']['score_composed'] < hi)
        label = f'{lo:.0f}-{hi:.0f}' if hi <= 100 else f'{lo:.0f}-100'
        histogram.append({'label': label, 'n': cnt})

    covered = sum(1 for r in records if any(r['scenario_name'] in t for t in ABILITY_MAP.values()))

    # data-driven highlights
    ranked = sorted(ability_rows, key=lambda a: -a['rate'])
    weakest = min(ability_rows, key=lambda a: a['rate'])
    failed_reasons = [(s, c) for s, c in status_counts.items() if s.startswith('Failed')]
    failed_reasons.sort(key=lambda x: -x[1])
    _reason_cn = {
        'Failed': '未归类失败',
        'Failed - Agent deviated from the route': '路线偏离',
        'Failed - Agent got blocked': '被堵',
        'Failed - Agent timed out': '超时',
    }
    reason_txt = '、'.join(f'{_reason_cn.get(s, s)} {c}' for s, c in failed_reasons)
    low_ds = sum(1 for r in records if r['scores']['score_composed'] < 20)
    top_collision = max(
        (('车辆', raw_inf.get('collisions_vehicle', 0)),
         ('静态物', raw_inf.get('collisions_layout', 0)),
         ('行人', raw_inf.get('collisions_pedestrian', 0))),
        key=lambda x: x[1],
    )
    observations = [
        '能力排序（成功率）：' + ' &gt; '.join(f'{a["ability"]} {a["rate"] * 100:.1f}%' for a in ranked),
        f'最弱能力为 {weakest["ability"]}：{weakest["success"]}/{weakest["n"]} 成功，'
        f'平均 DS {weakest["avg_ds"]:.1f}（全量平均 DS {score_sum / total:.1f}）',
        f'失败构成：{reason_txt}',
        f'DS 分布：{low_ds}/{n} 条路线低于 20 分',
        f'碰撞最多的是{top_collision[0]}碰撞（原始 {top_collision[1]} 次）',
    ]

    return {
        'n': n,
        'total': total,
        'status_counts': status_counts,
        'perfect': perfect,
        'completed': completed,
        'failed': failed,
        'ds': score_sum / total,
        'rc': route_sum / total,
        'penalty': penalty_sum / total,
        'success_count': sum(1 for r in records if clean_success(r)),
        'raw_inf': raw_inf,
        'inf_per_km': inf_per_km,
        'km_driven': km_driven,
        'length_km': length_km,
        'game_h': game_h,
        'system_h': system_h,
        'ability_rows': ability_rows,
        'multi_ability': multi_ability,
        'scenario_rows': scenario_rows,
        'town_rows': town_rows,
        'weather_rows': weather_rows,
        'histogram': histogram,
        'covered': covered,
        'observations': observations,
        'records': records,
    }


def write_csv(path, header, rows):
    with open(path, 'w', encoding='utf-8') as fd:
        fd.write(','.join(header) + '\n')
        for row in rows:
            fd.write(','.join(row) + '\n')


def bar_html(rate, max_rate=1.0, color='#2f7ed8'):
    width = 0 if max_rate <= 0 else max(0.0, min(1.0, rate / max_rate)) * 100
    return (f'<div class="bar"><div class="bar-fill" style="width:{width:.1f}%;'
            f'background:{color}"></div></div>')


def build_html(meta, stats):
    e = html.escape
    obs_html = '\n'.join(f'<li>{o}</li>' for o in stats['observations'])
    ability_rows = stats['ability_rows']
    max_rate = max([1e-9] + [a['rate'] for a in ability_rows])

    ability_tr = '\n'.join(
        f"<tr><td class='name'>{e(a['ability'])}</td><td class='num'>{a['n']}</td>"
        f"<td class='num'>{a['success']}</td>"
        f"<td class='num'><b>{pct(a['rate'])}</b></td>"
        f"<td>{bar_html(a['rate'], max_rate)}</td>"
        f"<td class='num'>{fmt(a['avg_ds'], 1)}</td><td class='num'>{fmt(a['avg_rc'], 1)}</td></tr>"
        for a in ability_rows
    )


    status_tr = '\n'.join(
        f"<tr><td class='name'>{e(status)}</td><td class='num'>{cnt}</td>"
        f"<td class='num'>{cnt / stats['n'] * 100:.1f}%</td>"
        f"<td>{bar_html(cnt / stats['n'], 1.0, '#6aa84f')}</td></tr>"
        for status, cnt in stats['status_counts'].most_common()
    )

    inf_rows = []
    for key in INFRACTION_ORDER:
        raw = stats['raw_inf'].get(key, 0)
        per_km = stats['inf_per_km'].get(key, 0.0)
        inf_rows.append(
            f"<tr><td class='name'>{e(INFRACTION_LABELS[key])}</td>"
            f"<td class='num'>{raw}</td>"
            f"<td class='num'>{per_km:.2f}</td></tr>"
        )
    inf_tr = '\n'.join(inf_rows)

    scen_tr = '\n'.join(
        f"<tr><td class='name'>{e(s['scenario'])}</td><td class='num'>{s['n']}</td>"
        f"<td class='num'>{s['success']}</td>"
        f"<td class='num'><b>{pct(s['rate'])}</b></td>"
        f"<td>{bar_html(s['rate'], 1.0, '#e06666' if s['rate'] < 0.1 else '#6aa84f')}</td>"
        f"<td class='num'>{fmt(s['avg_ds'], 1)}</td><td class='num'>{fmt(s['avg_rc'], 1)}</td></tr>"
        for s in stats['scenario_rows']
    )

    town_tr = '\n'.join(
        f"<tr><td class='name'>{e(t['town'])}</td><td class='num'>{t['n']}</td>"
        f"<td class='num'>{t['success']}</td><td class='num'>{pct(t['rate'])}</td>"
        f"<td>{bar_html(t['rate'], 1.0, '#6aa84f')}</td>"
        f"<td class='num'>{fmt(t['avg_ds'], 1)}</td><td class='num'>{fmt(t['avg_rc'], 1)}</td></tr>"
        for t in stats['town_rows']
    )

    weather_tr = '\n'.join(
        f"<tr><td class='name'>{e(w['weather'])}</td><td class='num'>{w['n']}</td>"
        f"<td class='num'>{w['success']}</td><td class='num'>{pct(w['rate'])}</td>"
        f"<td class='num'>{fmt(w['avg_ds'], 1)}</td></tr>"
        for w in stats['weather_rows']
    )

    max_hist = max([1] + [h['n'] for h in stats['histogram']])
    hist_html = '\n'.join(
        f"<div class='hcol'><div class='hbar' style='height:{h['n'] / max_hist * 120:.0f}px'>"
        f"<span>{h['n']}</span></div><div class='hlabel'>{h['label']}</div></div>"
        for h in stats['histogram']
    )

    route_tr = '\n'.join(
        f"<tr class='{('ok' if r['status'] in ('Perfect', 'Completed') else 'bad')}'>"
        f"<td>{r['index']}</td><td>{e(r['route_id'])}</td><td>{e(r['scenario_name'])}</td>"
        f"<td>{e(r['town_name'])}</td><td class='num'>{r['weather_id']}</td>"
        f"<td class='num'>{fmt(r['scores']['score_composed'], 1)}</td>"
        f"<td class='num'>{fmt(r['scores']['score_route'], 1)}</td>"
        f"<td class='num'>{fmt(r['scores']['score_penalty'], 2)}</td>"
        f"<td class='num'>{sum(len(v) for v in r['infractions'].values())}</td>"
        f"<td>{e(r['status'])}</td></tr>"
        for r in stats['records']
    )

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>{e(meta['title'])}</title>
<style>
  :root {{ --ink:#1f2933; --muted:#66727f; --line:#e3e8ee; --bg:#f6f8fa; --accent:#2f6fd0; }}
  * {{ box-sizing: border-box; }}
  body {{ margin:0; padding:32px 28px 64px; background:var(--bg); color:var(--ink);
         font:14px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif; }}
  .wrap {{ max-width:1080px; margin:0 auto; }}
  h1 {{ font-size:24px; margin:0 0 4px; }}
  h2 {{ font-size:17px; margin:36px 0 10px; padding-bottom:6px; border-bottom:1px solid var(--line); }}
  .sub {{ color:var(--muted); margin-bottom:22px; }}
  .cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:12px; margin:18px 0 8px; }}
  .card {{ background:#fff; border:1px solid var(--line); border-radius:10px; padding:14px 16px; }}
  .card .k {{ color:var(--muted); font-size:12px; }}
  .card .v {{ font-size:24px; font-weight:650; margin-top:2px; }}
  .card .v small {{ font-size:12px; font-weight:400; color:var(--muted); }}
  table {{ width:100%; border-collapse:collapse; background:#fff; border:1px solid var(--line);
           border-radius:10px; overflow:hidden; font-size:13px; }}
  th, td {{ padding:7px 10px; border-bottom:1px solid #eef1f4; text-align:left; }}
  th {{ background:#fbfcfd; color:var(--muted); font-weight:600; font-size:12px; }}
  tr:last-child td {{ border-bottom:none; }}
  td.num {{ text-align:right; font-variant-numeric:tabular-nums; }}
  td.name {{ white-space:nowrap; }}
  .bar {{ height:8px; background:#eef1f4; border-radius:4px; overflow:hidden; min-width:70px; }}
  .bar-fill {{ height:100%; border-radius:4px; }}
  .hist {{ display:flex; align-items:flex-end; gap:18px; padding:14px 18px 8px; background:#fff;
           border:1px solid var(--line); border-radius:10px; }}
  .hcol {{ flex:1; text-align:center; }}
  .hbar {{ background:linear-gradient(180deg,#7fb0f2,#2f6fd0); border-radius:5px 5px 0 0; position:relative; min-height:2px; }}
  .hbar span {{ position:absolute; top:-18px; left:0; right:0; font-size:11px; color:var(--muted); }}
  .hlabel {{ font-size:11px; color:var(--muted); margin-top:6px; }}
  .meta {{ color:var(--muted); font-size:12px; }}
  .note {{ background:#fffbea; border:1px solid #f5e3a3; border-radius:8px; padding:10px 14px; font-size:13px; }}
  code {{ background:#eef1f4; padding:1px 5px; border-radius:4px; font-size:12px; }}
  .scroll {{ max-height:520px; overflow:auto; border:1px solid var(--line); border-radius:10px; }}
  .scroll table {{ border:none; border-radius:0; }}
  tr.ok td {{ background:#f3faf3; }}
  tr.bad td {{ background:#fff; }}
  .legend {{ font-size:12px; color:var(--muted); margin:6px 0 0; }}
  ul.obs {{ margin:10px 0 0; padding:14px 18px 14px 34px; background:#fff; border:1px solid var(--line);
            border-radius:10px; font-size:13px; }}
  ul.obs li {{ margin:2px 0; }}
</style>
</head>
<body><div class="wrap">
  <h1>{e(meta['title'])}</h1>
  <div class="sub">{e(meta['subtitle'])}</div>

  <div class="cards">
    <div class="card"><div class="k">Driving Score</div><div class="v">{stats['ds']:.1f}<small> / 100</small></div></div>
    <div class="card"><div class="k">Route Completion</div><div class="v">{stats['rc']:.1f}<small> %</small></div></div>
    <div class="card"><div class="k">Infraction Penalty</div><div class="v">{stats['penalty']:.2f}</div></div>
    <div class="card"><div class="k">Success Rate</div><div class="v">{stats['success_count'] / stats['n'] * 100:.1f}<small> % ({stats['success_count']}/{stats['n']})</small></div></div>
    <div class="card"><div class="k">Multi-Ability</div><div class="v">{stats['multi_ability'] * 100:.1f}<small> %</small></div></div>
  </div>
  <div class="legend">Multi-Ability = 5 项能力成功率（Overtaking / Merging / Emergency_Brake / Give_Way / Traffic_Sign）的等权平均，
  与 <code>metrics["Ability/Mean"]</code> 定义一致。</div>

  <h2>0. 关键观察</h2>
  <ul class="obs">{obs_html}</ul>

  <h2>1. 实验信息</h2>
  <table>
    <tr><th style="width:150px">项目</th><th>内容</th></tr>
    {meta['info_rows']}
  </table>

  <h2>2. Multi-Ability（多能力指标）</h2>
  <table>
    <tr><th>能力</th><th class="num">场景数</th><th class="num">成功数</th><th class="num">成功率</th><th style="width:150px">分布</th>
        <th class="num">平均 DS</th><th class="num">平均 RC</th></tr>
    {ability_tr}
    <tr><td class="name"><b>Multi-Ability</b></td><td class="num">-</td>
        <td class="num">-</td><td class="num"><b>{stats['multi_ability'] * 100:.1f}%</b></td>
        <td>{bar_html(stats['multi_ability'], max_rate)}</td><td class="num">-</td><td class="num">-</td></tr>
  </table>
  <p class="meta">成功率判定与官方统计一致：{stats['success_count']}/{stats['n']} 为「零违规完成」（Completed/Perfect 且无任何 infraction）；
  Traffic_Sign 额外要求 <code>score_route/100 &gt; junction_completion</code> 且无停车标志 / 闯红灯违规。
  一个场景类型可同时归属多个能力，因此各能力场景数之和为 {sum(a['n'] for a in stats['ability_rows'])}，
  大于路线总数 {stats['n']}。</p>

  <h2>3. 总体指标</h2>
  <table>
    <tr><th>指标</th><th class="num">数值</th><th>指标</th><th class="num">数值</th></tr>
    <tr><td>Avg. Driving Score</td><td class="num">{stats['ds']:.3f}</td><td>Avg. Route Completion</td><td class="num">{stats['rc']:.2f}%</td></tr>
    <tr><td>Avg. Infraction Penalty</td><td class="num">{stats['penalty']:.3f}</td><td>Success Rate</td><td class="num">{stats['success_count'] / stats['n'] * 100:.2f}%</td></tr>
    <tr><td>Perfect</td><td class="num">{stats['perfect']}</td><td>Completed（有违规）</td><td class="num">{stats['completed']}</td></tr>
    <tr><td>Failed</td><td class="num">{stats['failed']}</td><td>总里程 / 完成里程（per-km 分母）</td><td class="num">{stats['length_km']:.2f} / {stats['km_driven']:.2f} km</td></tr>
    <tr><td>Game 时间（4 worker 求和）</td><td class="num">{stats['game_h']:.2f} h</td><td>System 时间（4 worker 求和）</td><td class="num">{stats['system_h']:.1f} h</td></tr>
  </table>

  <h2>4. 路线终态分布</h2>
  <table>
    <tr><th>状态</th><th class="num">路线数</th><th class="num">占比</th><th style="width:200px">分布</th></tr>
    {status_tr}
  </table>

  <h2>5. 违规分布（per km，官方口径）</h2>
  <table>
    <tr><th>违规类型</th><th class="num">原始次数</th><th class="num">次/km（驶出车道为 km）</th></tr>
    {inf_tr}
  </table>
  <p class="meta">分母为按路线完成度加权的行驶里程 {stats['km_driven']:.2f} km（与官方 <code>compute_global_statistics</code> 一致）；
  「驶出车道」为百分比型指标（车道外行驶占比），数值口径与其他项不同，与官方 metrics 对齐。</p>

  <h2>6. Driving Score 分布</h2>
  <div class="hist">{hist_html}</div>

  <h2>7. 场景类型明细</h2>
  <table>
    <tr><th>场景类型</th><th class="num">n</th><th class="num">成功</th><th class="num">成功率</th><th style="width:150px">分布</th>
        <th class="num">平均 DS</th><th class="num">平均 RC</th></tr>
    {scen_tr}
  </table>

  <h2>8. 城市与天气</h2>
  <table>
    <tr><th>城市</th><th class="num">n</th><th class="num">成功</th><th class="num">成功率</th><th style="width:150px">分布</th>
        <th class="num">平均 DS</th><th class="num">平均 RC</th></tr>
    {town_tr}
  </table>
  <table style="margin-top:12px">
    <tr><th>天气 ID</th><th class="num">n</th><th class="num">成功</th><th class="num">成功率</th><th class="num">平均 DS</th></tr>
    {weather_tr}
  </table>

  <h2>9. 逐路线结果（{stats['n']} 条）</h2>
  <div class="scroll">
    <table>
      <tr><th class="num">#</th><th>route_id</th><th>场景</th><th>城市</th><th class="num">天气</th>
          <th class="num">DS</th><th class="num">RC</th><th class="num">Penalty</th><th class="num">违规</th><th>状态</th></tr>
      {route_tr}
    </table>
  </div>
  <p class="meta">生成时间 {e(meta['generated'])} · 数据来源 <code>{e(meta['source'])}</code></p>
</div></body></html>
"""


def build_markdown(meta, stats):
    lines = []
    lines.append(f"# {meta['title']}\n")
    lines.append(meta['subtitle'] + "\n")

    lines.append("## 0. 核心结果\n")
    lines.append("| 指标 | 数值 |")
    lines.append("| --- | ---: |")
    lines.append(f"| Driving Score | **{stats['ds']:.2f}** |")
    lines.append(f"| Route Completion | {stats['rc']:.2f}% |")
    lines.append(f"| Infraction Penalty | {stats['penalty']:.3f} |")
    lines.append(f"| Success Rate | {stats['success_count'] / stats['n'] * 100:.2f}% ({stats['success_count']}/{stats['n']}) |")
    lines.append(f"| **Multi-Ability** | **{stats['multi_ability'] * 100:.1f}%** |\n")

    lines.append("## 1. 关键观察\n")
    for o in stats['observations']:
        lines.append('- ' + o.replace(' &gt; ', ' > '))
    lines.append("")

    lines.append("## 2. Multi-Ability\n")
    lines.append("| 能力 | 场景数 | 成功数 | 成功率 | 平均 DS | 平均 RC |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for a in stats['ability_rows']:
        lines.append(f"| {a['ability']} | {a['n']} | {a['success']} | {a['rate'] * 100:.1f}% | {a['avg_ds']:.1f} | {a['avg_rc']:.1f} |")
    lines.append(f"| **Multi-Ability** | - | - | **{stats['multi_ability'] * 100:.1f}%** | - | - |\n")

    lines.append("## 3. 总体指标\n")
    lines.append(f"- 路线数：{stats['n']}（Perfect {stats['perfect']} / Completed {stats['completed']} / Failed {stats['failed']}）")
    lines.append(f"- 总里程：{stats['length_km']:.2f} km；Game 时间 {stats['game_h']:.2f} h；System 时间 {stats['system_h']:.1f} h（4 worker 求和）\n")

    lines.append("## 4. 违规（次/km）\n")
    lines.append("| 违规类型 | 原始次数 | 次/km（驶出车道为 km） |")
    lines.append("| --- | ---: | ---: |")
    for key in INFRACTION_ORDER:
        raw = stats['raw_inf'].get(key, 0)
        per_km = stats['inf_per_km'].get(key, 0.0)
        lines.append(f"| {INFRACTION_LABELS[key]} | {raw} | {per_km:.2f} |")
    lines.append("")

    lines.append("## 5. 场景类型明细\n")
    lines.append("| 场景 | n | 成功 | 成功率 | 平均 DS | 平均 RC |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for s in stats['scenario_rows']:
        lines.append(f"| {s['scenario']} | {s['n']} | {s['success']} | {s['rate'] * 100:.1f}% | {s['avg_ds']:.1f} | {s['avg_rc']:.1f} |")
    lines.append("")

    lines.append("## 6. 城市 / 天气\n")
    lines.append("| 城市 | n | 成功 | 成功率 | 平均 DS |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    for t in stats['town_rows']:
        lines.append(f"| {t['town']} | {t['n']} | {t['success']} | {t['rate'] * 100:.1f}% | {t['avg_ds']:.1f} |")
    lines.append("")
    lines.append("| 天气 | n | 成功 | 成功率 | 平均 DS |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    for w in stats['weather_rows']:
        lines.append(f"| {w['weather']} | {w['n']} | {w['success']} | {w['rate'] * 100:.1f}% | {w['avg_ds']:.1f} |")
    lines.append("")

    lines.append("## 7. 说明\n")
    if meta.get('command'):
        lines.append(f"- 运行命令：`{meta['command']}`")
    lines.append(f"- 数据来源：`{meta['source']}`")
    lines.append("- 成功率判定：Completed/Perfect 且无任何 infraction；Traffic_Sign 额外要求完成度 > junction_completion 且无停车标志/闯红灯违规。")
    lines.append("- Multi-Ability 与 `metrics[\"Ability/Mean\"]` 一致，为 5 项能力成功率的等权平均。")
    lines.append(f"- 生成时间：{meta['generated']}")
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--result', required=True, help='merged simulation_results.json')
    parser.add_argument('--out', required=True, help='output directory')
    parser.add_argument('--title', default=None)
    parser.add_argument('--command', default=None, help='optional command line / run note')
    args = parser.parse_args()

    with open(args.result) as fd:
        data = json.load(fd)
    records = data['_checkpoint']['records']
    stats = collect(records)

    os.makedirs(args.out, exist_ok=True)

    run_dir = os.path.basename(os.path.dirname(os.path.abspath(args.result)))
    exp_dir = os.path.basename(os.path.dirname(os.path.dirname(os.path.abspath(args.result))))
    title = args.title or f'Evaluation Report — {run_dir}'
    subtitle = f'{exp_dir} / {run_dir} · {len(records)} routes'

    generated = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    info_rows = [
        ('实验目录', f'{exp_dir} / {run_dir}'),
        ('路线数', str(stats['n'])),
        ('数据文件', os.path.abspath(args.result)),
        ('生成时间', generated),
    ]
    if args.command:
        info_rows.insert(0, ('运行命令', f'<code>{html.escape(args.command)}</code>'))

    meta = {
        'title': title,
        'subtitle': subtitle,
        'source': os.path.abspath(args.result),
        'generated': generated,
        'info_rows': '\n'.join(
            f'<tr><td>{html.escape(k)}</td><td>{v if k == "运行命令" else html.escape(str(v))}</td></tr>'
            for k, v in info_rows
        ),
    }
    meta['title'] = title
    meta['command'] = args.command or ''

    with open(os.path.join(args.out, 'report.html'), 'w', encoding='utf-8') as fd:
        fd.write(build_html(meta, stats))
    with open(os.path.join(args.out, 'report.md'), 'w', encoding='utf-8') as fd:
        fd.write(build_markdown(meta, stats))

    write_csv(
        os.path.join(args.out, 'multi_ability.csv'),
        ['ability', 'scenarios', 'success', 'success_rate', 'avg_ds', 'avg_rc'],
        [[a['ability'], str(a['n']), str(a['success']), f"{a['rate']:.4f}",
          f"{a['avg_ds']:.2f}", f"{a['avg_rc']:.2f}"] for a in stats['ability_rows']]
        + [['Multi-Ability', '', '', f"{stats['multi_ability']:.4f}", '', '']],
    )
    write_csv(
        os.path.join(args.out, 'scenario_breakdown.csv'),
        ['scenario', 'routes', 'success', 'success_rate', 'avg_ds', 'avg_rc'],
        [[s['scenario'], str(s['n']), str(s['success']), f"{s['rate']:.4f}",
          f"{s['avg_ds']:.2f}", f"{s['avg_rc']:.2f}"] for s in stats['scenario_rows']],
    )
    write_csv(
        os.path.join(args.out, 'town_breakdown.csv'),
        ['town', 'routes', 'success', 'success_rate', 'avg_ds', 'avg_rc'],
        [[t['town'], str(t['n']), str(t['success']), f"{t['rate']:.4f}",
          f"{t['avg_ds']:.2f}", f"{t['avg_rc']:.2f}"] for t in stats['town_rows']],
    )
    write_csv(
        os.path.join(args.out, 'route_details.csv'),
        ['index', 'route_id', 'scenario', 'town', 'weather', 'score_composed', 'score_route',
         'score_penalty', 'num_infractions', 'status', 'route_length_m', 'duration_game_s'],
        [[str(r['index']), r['route_id'], r['scenario_name'], r['town_name'], str(r['weather_id']),
          f"{r['scores']['score_composed']:.2f}", f"{r['scores']['score_route']:.2f}",
          f"{r['scores']['score_penalty']:.3f}",
          str(sum(len(v) for v in r['infractions'].values())), r['status'],
          f"{r['meta']['route_length']:.1f}", f"{r['meta']['duration_game']:.1f}"]
         for r in stats['records']],
    )

    print(f'Multi-Ability: {stats["multi_ability"] * 100:.2f}%')
    for a in stats['ability_rows']:
        print(f'  {a["ability"]:16s} {a["success"]:3d}/{a["n"]:3d} = {a["rate"] * 100:5.1f}%')
    print(f'wrote -> {args.out}')


if __name__ == '__main__':
    main()
