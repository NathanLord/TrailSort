<template>
    <div>
        
        <v-container class="fill-height d-flex justify-center align-center">
            <v-row justify="center">
                <v-col cols="12" md="8" lg="6">

                    <v-btn class="mb-4" color="primary" v-if="authStore.isAuthenticated && authStore.role === 'admin'" @click="navigateToEditor">Publish Blog</v-btn>

                    <BlogPosts> </BlogPosts>
                
                </v-col>
            </v-row>
        </v-container>
        
    </div>
</template>

<script setup>
import { useRouter } from 'vue-router'
import { useAuthStore } from '@/stores/auth';
import BlogPosts from '../components/BlogPosts.vue';

const router = useRouter()
const authStore = useAuthStore()

const navigateToEditor = () => {
    if (!authStore.isAuthenticated) {
    alert('Access Denied! You must be logged in.')
    return
  }

  if (authStore.role !== 'admin') {
    alert('Access Denied! You must be an admin.')
    return
  }

  router.push({ name: 'blogEditor' })
}
</script>