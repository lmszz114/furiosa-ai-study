class Animal:
    def __init__(self, name):          # 객체를 만들 때 저절로 실행된다
        self.name = name               # self는 만들어지는 객체 자신이다

    def hello(self):
        return f'{self.name}: 안녕'

class Dog(Animal):                     # Animal을 물려받는다
    def __init__(self, name, age):
        super().__init__(name)         # 부모의 __init__을 먼저 부른다
        self.age = age

    def bark(self):
        return f'{self.name}({self.age}살): 멍멍'

dog = Dog('초코', 3)
print(dog.hello())                     # 부모에게 물려받은 기능
print(dog.bark())                      # 새로 만든 기능
