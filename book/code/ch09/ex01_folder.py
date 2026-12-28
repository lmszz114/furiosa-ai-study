from tensorflow.keras.utils import image_dataset_from_directory

path = './data/flowers/'
data = image_dataset_from_directory(
    path,
    image_size=(64, 64),                       # 크기를 하나로 맞춘다
    batch_size=32,
    seed=1,
)
print('라벨 순서 :', data.class_names)

for x, y in data.take(1):                      # 배치 하나만 꺼내 본다
    print(x.shape, y.shape)
    print('값의 범위 :', float(x[0].numpy().min()), '~', float(x[0].numpy().max()))
    print('정답 :', y[:10].numpy())
