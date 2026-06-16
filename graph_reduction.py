import numpy as np

# Constants
INF = float('inf')


# Initialize attributes for each node
# NB_NODE = 10  # Replace with the actual number of nodes
# Node_Neibors = {i: [] for i in range(1, NB_NODE + 1)}
# Node_Degree = {i: 0 for i in range(1, NB_NODE + 1)}
# deleted = {i: False for i in range(1, NB_NODE + 1)}
# fixed = {i: False for i in range(1, NB_NODE + 1)}

def reduce_graph_feature_adj(Node_Neibors, inf_print=True):
    NB_NODE = Node_Neibors.size(0)
    deleted = np.zeros(NB_NODE).astype(bool)
    fixed = np.zeros(NB_NODE).astype(bool)
    branched_global = np.zeros(NB_NODE).astype(bool)
    involved_global = np.zeros(NB_NODE).astype(bool)
    for node in range(0, NB_NODE):
        if deleted[node]:
            continue

        marked = set()
        branched = set()
        involved = set()

        marked.add(node)
        for neighbor in Node_Neibors[node].coo()[1].numpy():
            marked.add(neighbor)

        for neighbor in Node_Neibors[node].coo()[1].numpy():
            if fixed[neighbor]:
                branched.add(neighbor)
                continue
            for neighbor2 in Node_Neibors[int(neighbor)].coo()[1].numpy():
                if neighbor2 not in marked:
                    branched.add(neighbor)
                    branched_global[neighbor] = True
                    break

        for neighbor in Node_Neibors[node].coo()[1].numpy():
            if neighbor in branched:
                continue
            for neighbor2 in Node_Neibors[int(neighbor)].coo()[1].numpy():
                if neighbor2 in branched:
                    involved.add(neighbor)
                    involved_global[neighbor] = True
                    break
            if neighbor not in involved:
                fixed[node] = True
                break

        if fixed[node]:
            for neighbor in Node_Neibors[node].coo()[1].numpy():
                if neighbor not in branched:
                    deleted[neighbor] = True

        # Clear temporary sets
        marked.clear()
        involved.clear()
        branched.clear()

    if inf_print:
        print(
            f"Graph reduced: #nb_fixed {fixed.sum()} remaining {sum(not deleted[n] for n in range(0, NB_NODE))}")
    involved_global = involved_global & (~fixed) & (~deleted)
    branched_global = branched_global & (~involved_global) & (~fixed) & (~deleted)
    return fixed, deleted, np.vstack([fixed, deleted, branched_global, involved_global]).transpose()


def reduce_graph_feature(Node_Neibors, inf_print=True):
    NB_NODE = len(Node_Neibors)
    deleted = np.zeros(NB_NODE).astype(bool)
    fixed = np.zeros(NB_NODE).astype(bool)
    branched_global = np.zeros(NB_NODE).astype(bool)
    involved_global = np.zeros(NB_NODE).astype(bool)
    for node in range(0, NB_NODE):
        if deleted[node]:
            continue

        marked = set()
        branched = set()
        involved = set()

        marked.add(node)
        for neighbor in Node_Neibors[node]:
            marked.add(neighbor)

        for neighbor in Node_Neibors[node]:
            if fixed[neighbor]:
                branched.add(neighbor)
                continue
            for neighbor2 in Node_Neibors[neighbor]:
                if neighbor2 not in marked:
                    branched.add(neighbor)
                    branched_global[neighbor] = True
                    break

        for neighbor in Node_Neibors[node]:
            if neighbor in branched:
                continue
            for neighbor2 in Node_Neibors[neighbor]:
                if neighbor2 in branched:
                    involved.add(neighbor)
                    involved_global[neighbor] = True
                    break
            if neighbor not in involved:
                fixed[node] = True
                break

        if fixed[node]:
            for neighbor in Node_Neibors[node]:
                if neighbor not in branched:
                    deleted[neighbor] = True
        #     for item in branched:
        #         branched_global[item] = True
        # else:
        #     for item in involved:
        #         involved_global[item] = True

        # Clear temporary sets
        marked.clear()
        involved.clear()
        branched.clear()

    if inf_print:
        print(
            f"Graph reduced: #nb_fixed {fixed.sum()} remaining {sum(not deleted[n] for n in range(0, NB_NODE))}")
    involved_global = involved_global & (~fixed) & (~deleted)
    branched_global = branched_global & (~involved_global) & (~fixed) & (~deleted)
    return fixed, deleted, np.vstack([fixed, deleted, branched_global, involved_global]).transpose()


def reduce_graph_analysis(Node_Neibors):
    NB_NODE = len(Node_Neibors)
    deleted = {i: False for i in range(0, NB_NODE)}
    fixed = {i: False for i in range(0, NB_NODE)}
    for node in range(0, NB_NODE):
        marked = set()
        branched = set()
        involved = set()

        marked.add(node)
        for neighbor in Node_Neibors[node]:
            marked.add(neighbor)

        for neighbor in Node_Neibors[node]:
            for neighbor2 in Node_Neibors[neighbor]:
                if neighbor2 not in marked:
                    branched.add(neighbor)
                    break

        for neighbor in Node_Neibors[node]:
            if neighbor in branched:
                continue
            for neighbor2 in Node_Neibors[neighbor]:
                if neighbor2 in branched:
                    involved.add(neighbor)
                    break
            if neighbor not in involved:
                fixed[node] = True
                break

        if fixed[node]:
            for neighbor in Node_Neibors[node]:
                if neighbor not in branched:
                    deleted[neighbor] = True

        # Clear temporary sets
        marked.clear()
        involved.clear()
        branched.clear()

    # Reduce adjacency list
    NB_FIXED = 0
    # Node_Degree = {i: 0 for i in range(0, NB_NODE)}
    New_Node_Neibors = {i: [] for i in range(0, NB_NODE)}
    for node in range(0, NB_NODE):
        if fixed[node]:
            NB_FIXED += 1
        if deleted[node]:
            continue

        # Update adjacency list to remove deleted nodes
        New_Node_Neibors[node] = [neigh for neigh in Node_Neibors[node] if not deleted[neigh]]
        # Node_Degree[node] = len(Node_Neibors[node])

    print(
        f"Graph reduced: #nb_fixed {NB_FIXED} remaining {sum(not deleted[n] for n in range(0, NB_NODE))}")
    return fixed, deleted, New_Node_Neibors


def reduce_graph2(Node_Neibors, inf_print=True):
    NB_NODE = len(Node_Neibors)
    deleted = np.zeros(NB_NODE).astype(bool)
    fixed = np.zeros(NB_NODE).astype(bool)
    for node in range(0, NB_NODE):
        if deleted[node]:
            continue

        marked = set()
        branched = set()
        involved = set()

        marked.add(node)
        for neighbor in Node_Neibors[node]:
            marked.add(neighbor)

        for neighbor in Node_Neibors[node]:
            if fixed[neighbor]:
                branched.add(neighbor)
                continue
            for neighbor2 in Node_Neibors[neighbor]:
                if neighbor2 not in marked:
                    branched.add(neighbor)
                    break

        for neighbor in Node_Neibors[node]:
            if neighbor in branched:
                continue
            for neighbor2 in Node_Neibors[neighbor]:
                if neighbor2 in branched:
                    involved.add(neighbor)
                    break
            if neighbor not in involved:
                fixed[node] = True
                break

        if fixed[node]:
            for neighbor in Node_Neibors[node]:
                if neighbor not in branched:
                    deleted[neighbor] = True

        # Clear temporary sets
        marked.clear()
        involved.clear()
        branched.clear()

    # Reduce adjacency list
    NB_FIXED = 0
    # Node_Degree = {i: 0 for i in range(0, NB_NODE)}
    New_Node_Neibors = {i: [] for i in range(0, NB_NODE)}
    for node in range(0, NB_NODE):
        if fixed[node]:
            NB_FIXED += 1
        if deleted[node]:
            continue

        # Update adjacency list to remove deleted nodes
        New_Node_Neibors[node] = [neigh for neigh in Node_Neibors[node] if not deleted[neigh]]
        # Node_Degree[node] = len(Node_Neibors[node])

    if inf_print:
        print(
            f"Graph reduced: #nb_fixed {NB_FIXED} remaining {sum(not deleted[n] for n in range(0, NB_NODE))}")
    return fixed, deleted, New_Node_Neibors


def reduce_graph(Node_Neibors):
    NB_NODE = len(Node_Neibors)
    Que = np.zeros(NB_NODE + 1, dtype=int)
    Fixed = np.zeros(NB_NODE + 1, dtype=int)
    Deleted = np.zeros(NB_NODE + 1, dtype=int)
    Col = np.zeros(NB_NODE + 1, dtype=int)
    Dis = np.full(NB_NODE + 1, INF)
    InQue = np.zeros(NB_NODE + 1, dtype=int)

    NB_FIXED = 0
    for i in range(1, NB_NODE + 1):
        if Deleted[i]:
            continue

        Ql, Qr = 0, 0
        Que[Qr] = i
        Qr += 1
        Dis[i] = 0
        InQue[i] = 1
        ColCnt = 0

        while Ql != Qr:
            Me = Que[Ql]
            Ql += 1
            if Dis[Me] == 2:
                break
            for tt in Node_Neibors[Me]:
                if tt == Me:
                    continue
                if Dis[tt] <= 1:
                    continue
                if Dis[tt] > Dis[Me] + 1:
                    Dis[tt] = Dis[Me] + 1
                if not InQue[tt]:
                    Que[Qr] = tt
                    Qr += 1
                    InQue[tt] = 1
                if Dis[tt] == 2 and Dis[Me] == 1 and Col[Me] == 0:
                    Col[Me] = 1
                    ColCnt += 1
                    break

        NeiNum = 0
        for j in range(1, Qr):
            if Dis[Que[j]] == 2:
                break
            NeiNum += 1
            if Col[Que[j]] == 1:
                continue
            Me = Que[j]
            for tt in Node_Neibors[Me]:
                if tt == Me:
                    continue
                if Col[tt] == 1:
                    ColCnt += 1
                    Col[Me] = 2
                    break

        if ColCnt < NeiNum:
            Fixed[i] = 1
            for j in range(1, Qr):
                tt = Que[j]
                if Dis[tt] == 2:
                    break
                if Col[tt] != 1:
                    Deleted[tt] = 1

        # Reset distance, color, and queue status
        for j in range(Qr):
            Me = Que[j]
            Dis[Me] = INF
            Col[Me] = 0
            InQue[Me] = 0

    NB_UNFIXED = 0
    Node_Degree = {i: 0 for i in range(1, NB_NODE + 1)}
    for i in range(1, NB_NODE + 1):
        if Deleted[i]:
            # deleted[i] = True
            continue
        if Fixed[i]:
            # fixed[i] = True
            NB_FIXED += 1
        else:
            NB_UNFIXED += 1

        # Clean up adjacency list
        Node_Neibors[i] = [tt for tt in Node_Neibors[i] if not Deleted[tt]]
        Node_Degree[i] = len(Node_Neibors[i])

    print(f"Reduced graph: #nb_fixed {NB_FIXED}, remaining {NB_FIXED + NB_UNFIXED}")
    return Fixed, Deleted, Node_Neibors
