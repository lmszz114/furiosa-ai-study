# def father(name):

class Father:
    def __init__(self, name):
        self.name = name
        print("Father __init__ 실행됨")
        print(self.name, "아빠")
    babo = 4

aaa = Father("python")  # python 아빠

print("=========================")
class Son(Father):
    def __init__(self, name):
        print("Son __init__ 시작")
        super().__init__(name)
        print("Son __init__ 종료")

    genius = 5

bbb = Son("keras")

# Results
# Father __init__ 실행됨
# python 아빠
# =========================
# Son __init__ 시작
# Father __init__ 실행됨
# keras 아빠
# Son __init__ 종료

# 바보 + 천재 = 9
# 되게 만들어보기
class Son(Father):
    def __init__(self, name):
        print("Son __init__ 시작")
        super().__init__(name)
        print("Son __init__ 종료")
        print("바보 + 천재 =", super().babo + self.genius)
        print("바보 + 천재 =", self.babo + self.genius)

    genius = 5

# Father __init__ 실행됨
# python 아빠
# =========================
# Son __init__ 시작
# Father __init__ 실행됨
# keras 아빠
# Son __init__ 종료

print(bbb.genius)
print(Son.genius)
print(aaa.babo) 
print(Father.babo)
print(bbb.babo)
print(Son.babo)
# 5
# 5
# 4
# 4
# 4
# 4