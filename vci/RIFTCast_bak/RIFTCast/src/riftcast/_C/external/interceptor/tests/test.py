# import unittest

# import interceptor

# class TestConnection(unittest.TestCase):
#     def setUp(self):
#         pass

#     def tearDown(self):
#         pass

#     def test_upper(self):
#         # s = interceptor.Server
#         server = interceptor.Server(2048)

#         server.run()
#         import time
#         time.sleep(3)
        
#         # del server
        
#         # time.sleep(10)



# if __name__ == '__main__':
#     unittest.main()


import interceptor

server = interceptor.Server(2048)
server.run()
import time
time.sleep(5)
