# def father(name):

class Father:
    def __init__(self, name):
        self.name = name
        print("Father __init__ 실행됨")
        print(self.name, "아빠")

aaa = Father("python")  # python 아빠

print("=========================")
class Son(Father):
    def __init__(self, name):
        print("Son __init__ 시작")
        super().__init__(name)
        print("Son __init__ 종료")


bbb = Son("keras")

# Results
# Father __init__ 실행됨
# python 아빠
# =========================
# Son __init__ 시작
# Father __init__ 실행됨
# keras 아빠
# Son __init__ 종료