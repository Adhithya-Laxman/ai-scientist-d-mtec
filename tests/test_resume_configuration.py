import unittest
from copy import deepcopy
from ai_scientist_harness.resume_configuration import compatible

class ResumeConfigurationTests(unittest.TestCase):
    def test_only_credential_capacity_may_change(self):
        old = dict(code={'f':'hash'}, models=['original'], execution={'max_attempts':1},
                   scheduler=dict(independent_users=3, requests_per_minute_per_user=15))
        new=deepcopy(old);new['scheduler']['independent_users']=2
        self.assertTrue(compatible(old,new));self.assertEqual(old['scheduler']['independent_users'],3)
        for key,value in [('code',{}),('models',['different']),('execution',{'max_attempts':2})]:
            changed=deepcopy(new);changed[key]=value;self.assertFalse(compatible(old,changed))
        for scheduler in [dict(independent_users=2,requests_per_minute_per_user=30),
                          dict(independent_users=2,requests_per_minute_per_user=15,credential_rates=[15,20])]:
            changed=deepcopy(new);changed['scheduler']=scheduler;self.assertFalse(compatible(old,changed))
