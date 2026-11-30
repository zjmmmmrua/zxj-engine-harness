# ��ѵ���� Harness �� ���Ӷ���Դ��ֿ�

�������̴�ѧ zjmmm �ӡ������ύ�Ŀɸ���Դ�������޷�Χ��������֤��¼��

## �汾

�˷�֧��Ӧ **r4**��r4-20261130 �� r5-20261130 ������ԵĹ̶���ѡ��main Ϊ���º�ѡ�������õ� contest_submission.py��baselines �� contest_harness SDK ��Դ���ṩ��

��Դ�����Ӵ�ǰԴ��λ�� https://github.com/zzt-Cu/zxj-bearing-rul/tree/r4-20261130 ������Ǩ�Ƶ�������дȨ�޵Ĳֿ⣬���������´����ٷ�SDK��contest_harness 1.0.5��ٷ����߽ӿ����Ա����ṩ��SDK/��������������ԭ�ļ���ע�͡�����˵����https://rsi-index.115.zone/#rules ��

## �㷨��߽�

��ƽ̨�ṩ�Ĺٷ���������ʵ��ѵ������Ȩ�ؼ�Adam�Ż���״̬��A���࣬B/C�ع飻����/Ŀ������ͼܹ����ø�ģ�ͣ�B�̳���������������չ��ÿ����ʵ����ƽ̨ģ�����أ�������ʷ��ʵ�顢ѡ���ع�������ʵ���¼��������ֻ֤���ڲ�����ѡ�񣬲������ݶ�ѵ�������ͳ��������������������/��ǩ������ID��metadata����Ԥ�����롣

r4��A/C��epoch������Ѽ��㣻B���ֱ���ѧϰ��0.03�����켣Ȩ��ƽ����C����40epoch��ѧϰ��0.005������������������˲�������ƽ����

r5����r4��ֻ��C����Ԥ��40�ӳ���120epoch������ǽ��Ԥ��Լ����ѡ������ѣ�A/B��C�������Բ��䡣r5��������C RMSE��50.954312����50.639816��������ÿ��FD�Ӽ������ƣ���Դ�ɱ����������ܾݴ˳�ŵƽ̨������30/35�֡�

��֤ժҪ�������ļ�SHA256�� evidence/local-validation.json���̶���Ч�ظ��ı��ػطŲ�����ʵPyTRiO���ã�Ҳ���ǹٷ�����Ư������A/B��r5֤�ݼ̳�δ��ʵ�ֵ�r4���գ���ð������r5���С�

## ���������

��ȷ���ñ����������ף��ȼ��ر��ӽ�����r4 docker-save TAR��Ȼ��ִ�б���֧Dockerfile�������Ǳ������񣬲��ǿɴ�Docker Hub�������صĹٷ�����

```sh
docker load -i ��ѵ����_��ֺ�ѡr4_20261130.tar
docker build -f Dockerfile.rebuild --platform linux/amd64 --pull=false -t zxj-team:r4 .
docker run --rm --network none --read-only zxj-team:r4
docker save --platform linux/amd64 -o zxj-team-r4.tar zxj-team:r4
```

��ڣ�python3 /app/harness.py describe��train��predict������NumPy1.26.4��Python3.12��ʵ��Linux���񣩣�SDK1.0.5����Դ���ṩ��ֻ�й���Դ�룬û��Ȩ�ء����ݼ���API Key��TAR���ٷ���ģ�͡��������ݺ�������������ƽ̨ע�롣

SwanLab��Ŀ��https://swanlab.cn/@zjmmmm/zxj-engine/v1/59vihb/overview ������ʵ��������ֺ�ѡ�����ػط���ƽ̨���У������ɼ�¼ð������֤��
