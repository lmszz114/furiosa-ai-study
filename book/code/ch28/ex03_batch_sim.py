from collections import deque

#1. (이름, 도착한 단계, 만들 토큰 수). 한 단계에 요청마다 토큰 하나를 만든다
requests = [('A', 0, 8), ('B', 1, 2), ('C', 2, 10), ('D', 3, 2), ('E', 4, 3)]
slots = 2                                          # 한 번에 함께 처리하는 수

def simulate(continuous):
    waiting = deque(requests)
    running, lines, done, step = {}, {r[0]: '' for r in requests}, {}, 0
    while waiting or running:
        if continuous or not running:              # 정적 배칭은 모두 끝나야 받는다
            while waiting and len(running) < slots and waiting[0][1] <= step:
                name, _, tokens = waiting.popleft()
                running[name] = tokens
        for name, arrive, _ in requests:
            if name in running:
                lines[name] += '#'
            elif arrive <= step and name not in done:
                lines[name] += '.'                 # 기다리는 중
            else:
                lines[name] += ' '
        for name in list(running):
            running[name] -= 1
            if running[name] == 0:
                del running[name]
                done[name] = step + 1
        step += 1
    return lines, done, step

for title, mode in [('정적 배칭', False), ('연속 배칭', True)]:
    lines, done, step = simulate(mode)
    print(f'{title} : 모두 끝난 단계 {step}')
    for name, arrive, _ in requests:
        print(f'  {name} |{lines[name]}| {done[name] - arrive}단계 걸림')
