"""Audio signal-flow routing graph construction and Mermaid/JSON export (L2R)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict
import json

from .._core.models import CprChannel, CprRoutingEdge, CprRoutingGraph, CprRoutingNode


def _ensure_external_bus_node(
    uid: int,
    label: str | None,
    uid_to_node: dict[int, str],
    nodes: list[CprRoutingNode],
) -> str:
    existing = uid_to_node.get(uid)
    if existing is not None:
        return existing
    node_id = f"bus_{uid}"
    uid_to_node[uid] = node_id
    nodes.append(
        CprRoutingNode(
            node_id=node_id,
            name=label or f"Bus {uid}",
            kind="bus",
            channel_width=0,
            bus_uid=uid,
        )
    )
    return node_id


def build_routing_graph(channels: Sequence[CprChannel]) -> CprRoutingGraph:
    """Build a directed signal-flow graph of audio channels, busses, and sends."""
    nodes: list[CprRoutingNode] = []
    uid_to_node: dict[int, str] = {}
    included: list[tuple[str, CprChannel]] = []
    for ch in channels:
        if ch.channel_type == "vca":
            continue
        node_id = f"ch_{ch.index}"
        nodes.append(
            CprRoutingNode(
                node_id=node_id,
                name=ch.name or f"Channel {ch.index}",
                kind=ch.channel_type,
                channel_width=ch.channel_width,
                bus_uid=ch.bus_uid,
            )
        )
        if ch.bus_uid is not None and ch.bus_uid > 0:
            uid_to_node.setdefault(ch.bus_uid, node_id)
        if ch.output_bus_self_uid is not None and ch.output_bus_self_uid > 0:
            uid_to_node.setdefault(ch.output_bus_self_uid, node_id)
        included.append((node_id, ch))

    edges: list[CprRoutingEdge] = []
    for src_id, ch in included:
        if ch.output_bus_uid is not None and ch.output_bus_uid > 0:
            dst_id = _ensure_external_bus_node(ch.output_bus_uid, ch.output_bus_name, uid_to_node, nodes)
            if dst_id != src_id:
                edges.append(
                    CprRoutingEdge(source_id=src_id, target_id=dst_id, kind="main", enabled=ch.output_bus_enabled)
                )
        if ch.direct_routing is not None:
            for slot in ch.direct_routing.slots:
                if slot.slot_index == 0 or slot.destination_uid is None or slot.destination_uid <= 0:
                    continue
                dst_id = _ensure_external_bus_node(slot.destination_uid, slot.destination_name, uid_to_node, nodes)
                if dst_id != src_id:
                    edges.append(
                        CprRoutingEdge(
                            source_id=src_id,
                            target_id=dst_id,
                            kind="direct",
                            enabled=slot.enabled and not ch.direct_routing.bypassed,
                        )
                    )
        for send in ch.sends:
            if (
                isinstance(send.destination_id, int)
                and not isinstance(send.destination_id, bool)
                and send.destination_id > 0
            ):
                dst_id = _ensure_external_bus_node(send.destination_id, send.destination_name, uid_to_node, nodes)
                if dst_id != src_id:
                    edges.append(
                        CprRoutingEdge(
                            source_id=src_id,
                            target_id=dst_id,
                            kind="send",
                            enabled=send.enabled,
                            pre_fader=send.pre_fader,
                            level_db=send.level_db,
                        )
                    )
    return CprRoutingGraph(nodes=tuple(nodes), edges=tuple(edges))


def _sanitize_mermaid_label(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "#quot;")
        .replace("\n", " ")
        .replace("\r", " ")
    )


def _format_send_edge_label(edge: CprRoutingEdge) -> str:
    parts = ["pre" if edge.pre_fader else "post"]
    if edge.level_db is not None:
        parts.append(f"{edge.level_db:+.1f} dB")
    if not edge.enabled:
        parts.append("off")
    return "send " + ", ".join(parts)


def export_routing_mermaid(graph: CprRoutingGraph) -> str:
    """Render *graph* as a valid Mermaid ``flowchart LR`` diagram."""
    lines = ["flowchart LR"]
    for node in graph.nodes:
        safe = _sanitize_mermaid_label(f"{node.name} [{node.kind}]")
        lines.append(f'    {node.node_id}["{safe}"]')
    for edge in graph.edges:
        if edge.kind == "send":
            label = _sanitize_mermaid_label(_format_send_edge_label(edge))
            lines.append(f'    {edge.source_id} -.->|"{label}"| {edge.target_id}')
        elif edge.kind == "direct":
            if edge.enabled:
                lines.append(f'    {edge.source_id} -->|"direct"| {edge.target_id}')
            else:
                lines.append(f'    {edge.source_id} -.->|"direct (off)"| {edge.target_id}')
        elif not edge.enabled:
            lines.append(f'    {edge.source_id} -.->|"main (off)"| {edge.target_id}')
        else:
            lines.append(f"    {edge.source_id} --> {edge.target_id}")
    return "\n".join(lines) + "\n"


def export_routing_json(graph: CprRoutingGraph, *, indent: int = 2) -> str:
    """Serialize *graph* to JSON."""
    return json.dumps(asdict(graph), indent=indent)
