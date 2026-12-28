#1. Qwen3-8B의 config.json에 적힌 값
layers, hidden, ffn, vocab = 36, 4096, 12288, 151936
heads, kv_heads, head_dim = 32, 8, 128

attention = hidden * heads * head_dim * 2 + hidden * kv_heads * head_dim * 2
mlp = 3 * hidden * ffn
output = hidden * vocab                            # 마지막 층(단어 고르기)
used = layers * (attention + mlp) + output         # 토큰 하나에 쓰는 가중치
print(f'토큰 하나에 쓰는 가중치 : {used / 1e8:.1f}억 개')

#2. RNGD의 공개 사양
bandwidth = 1.5e12                                 # 초당 1.5TB를 읽는다
compute = 512e12                                   # FP8 연산을 초당 512조 번

read = used * 1 / bandwidth                        # FP8은 가중치 하나가 1바이트
calc = used * 2 / compute                          # 곱하기 한 번, 더하기 한 번
print(f'가중치를 읽는 시간      : {read * 1000:.2f} 밀리초')
print(f'계산하는 시간           : {calc * 1000:.2f} 밀리초')
print(f'요청 하나일 때의 한계   : 초당 {1 / read:.0f}토큰')
